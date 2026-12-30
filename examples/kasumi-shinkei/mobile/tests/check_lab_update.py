#!/usr/bin/env python3
"""Compare two locally built Shinkei Lab APKs before sending one to a phone.

python3 check_lab_update.py previous.apk candidate.apk [--same-engine]
Requires OpenSSL and nm (or set NM to llvm-nm). Runs Android apksigner if
available. Offline checks on trusted builds only, not a replacement for the
Android package verifier. Expects the single-DEX Lab layout and signing alias.
"""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import zipfile


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).digest()


def manifest(buf):
    # Read the compiled manifest's string pool and root attributes only.
    def word(i):
        return struct.unpack_from('<I', buf, i)[0]

    pos = 8
    strings = []
    while pos < len(buf):
        kind, head, size = struct.unpack_from('<HHI', buf, pos)
        require(8 <= head <= size <= len(buf) - pos, 'bad XML chunk')
        if kind == 1:
            utf8 = word(pos + 16) & 256
            for j in range(word(pos + 8)):
                p = pos + word(pos + 20) + word(pos + head + 4*j)
                if utf8:
                    for _ in range(2):
                        p += 2 if buf[p] & 128 else 1
                    strings.append(buf[p:buf.index(b'\0', p)].decode())
                else:
                    n = struct.unpack_from('<H', buf, p)[0]
                    require(n < 32768, 'long manifest string')
                    strings.append(buf[p+2:p+2+2*n].decode('utf-16le'))
        elif kind == 0x102:
            root = pos + head
            require(strings[word(root+4)] == 'manifest', 'unexpected XML root')
            start, width, count = struct.unpack_from('<HHH', buf, root+8)
            attrs = {}
            for j in range(count):
                p = root + start + width*j
                val = word(p+16)
                attrs[strings[word(p+4)]] = strings[val] if buf[p+15] == 3 else val
            return attrs
        pos += size
    raise ValueError('missing manifest')


def native_methods(buf):
    # Read actual ACC_NATIVE methods, not string matches in the DEX.
    def table(offset, width):
        n, start = struct.unpack_from('<II', buf, offset)
        return range(start, start + n*width, width)

    def word(i):
        return struct.unpack_from('<I', buf, i)[0]

    def leb(p):
        value = 0
        for shift in range(0, 35, 7):
            b = buf[p]
            p += 1
            value |= (b & 127) << shift
            if b < 128:
                return value, p
        raise ValueError('invalid DEX integer')

    def string(index):
        _, p = leb(word(strings[index]))
        return buf[p:buf.index(b'\0', p)].decode('ascii')

    strings, types, methods = table(56, 4), table(64, 4), table(88, 8)
    names = set()
    for c in table(96, 32):
        p = word(c + 24)
        if not p:
            continue
        static, p = leb(p)
        instance, p = leb(p)
        direct, p = leb(p)
        virtual, p = leb(p)
        for _ in range(2*(static+instance)):
            _, p = leb(p)
        for count in (direct, virtual):
            idx = 0
            for _ in range(count):
                delta, p = leb(p)
                idx += delta
                flags, p = leb(p)
                _, p = leb(p)
                if flags & 256:
                    cls = string(word(types[word(c)]))[1:-1]
                    name = string(word(methods[idx]+4))
                    symbol = 'Java_' + cls.replace('_', '_1').replace('/', '_') + '_' + name.replace('_', '_1')
                    require(symbol not in names, 'overloaded JNI method: ' + name)
                    names.add(symbol)
    require(names, 'no JNI methods')
    return names


def check_v1(z, tmp):
    # Verify signed manifest and every payload digest. Compare the signer
    # returned by OpenSSL, not a certificate picked from an unsigned list.
    sf = z.read('META-INF/SHINKEI.SF')
    mf = z.read('META-INF/MANIFEST.MF')
    (tmp/'sig').write_bytes(z.read('META-INF/SHINKEI.RSA'))
    (tmp/'sf').write_bytes(sf)
    subprocess.run(['openssl', 'cms', '-verify', '-binary', '-inform', 'DER',
                    '-in', 'sig', '-content', 'sf', '-noverify', '-signer', 'cert',
                    '-out', os.devnull], cwd=tmp, check=True, stderr=subprocess.PIPE)
    cert = (tmp/'cert').read_bytes()
    require(cert.count(b'BEGIN CERTIFICATE') == 1, 'expected one signer')
    require(b'SHA-256-Digest-Manifest: ' + base64.b64encode(digest(mf)) in sf.splitlines(),
            'manifest digest mismatch')
    entries = {}
    for part in mf.replace(b'\r\n ', b'').split(b'\r\n\r\n')[1:]:
        if not part:
            continue
        headers = dict(line.split(b': ', 1) for line in part.splitlines())
        entries[headers[b'Name'].decode()] = headers[b'SHA-256-Digest']
    payload = set(z.namelist()) - {'META-INF/SHINKEI.SF', 'META-INF/SHINKEI.RSA', 'META-INF/MANIFEST.MF'}
    require(set(entries) == payload, 'unexpected unsigned or missing files')
    for name in payload:
        require(base64.b64encode(digest(z.read(name))) == entries[name], 'changed file: ' + name)
    return cert


def inspect(path):
    if shutil.which('apksigner'):
        subprocess.run(['apksigner', 'verify', str(path)], check=True)
    with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(path) as z:
        tmp = Path(work)
        require(len(z.namelist()) == len(set(z.namelist())), 'duplicate APK entries')
        signer = check_v1(z, tmp)
        info = manifest(z.read('AndroidManifest.xml'))
        require(info['package'] == 'it.kasumi.shinkei.lab', 'wrong Lab package')
        require([n for n in z.namelist() if n.endswith('.dex')] == ['classes.dex'], 'expected one dex')
        so = z.read('lib/arm64-v8a/libshinkei.so')
        require(so[:6] == b'\x7fELF\x02\x01' and so[18:20] == b'\xb7\0', 'wrong ABI')
        (tmp/'lib.so').write_bytes(so)
        symbols = subprocess.check_output([os.getenv('NM', 'nm'), '-D', '--defined-only',
                                           str(tmp/'lib.so')], text=True)
        methods = native_methods(z.read('classes.dex'))
        missing = methods - {line.split()[-1] for line in symbols.splitlines() if line.strip()}
        require(not missing, 'missing JNI exports: ' + str(sorted(missing)))
        assets = {k: digest(z.read('assets/'+k)) for k in ('model.size', 'model.sha256', 'vocab.bin',
                                                           'kasumi-it-01.safetensors')}
        print(info['versionName'], 'code', info['versionCode'], 'JNI', len(methods),
              'GGUF bytes', struct.unpack('>Q', z.read('assets/model.size'))[0])
        return info['versionCode'], signer, assets, digest(so)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous')
    parser.add_argument('candidate')
    parser.add_argument('--same-engine', action='store_true')
    args = parser.parse_args()
    if not shutil.which('apksigner'):
        print('apksigner unavailable: v1 checks only, v2/v3 unverified')
    old, new = inspect(args.previous), inspect(args.candidate)
    require(new[0] > old[0], 'versionCode did not increase')
    require(old[1] == new[1], 'different signing certificates')
    require(old[2] == new[2], 'model, vocabulary or adapter changed')
    require(not args.same_engine or old[3] == new[3], 'native engine changed')
    print('Lab checks passed. Native engine:', 'identical' if old[3] == new[3] else 'changed')


if __name__ == '__main__':
    main()
