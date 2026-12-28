"""Verify the mobile output correction against NumPy without a model or JNI."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

raw = Path(sys.argv[1]).read_bytes()
if len(raw) != 4_944_216 or hashlib.sha256(raw).hexdigest() != (
    "b12a8fef70b1da4e8b507d4bca37b4144215546c3ae6eb1b8992b91c8153905e"
):
    raise ValueError("Unexpected LoRA payload")
start = 8 + int.from_bytes(raw[:8], "little")
meta = json.loads(raw[8:start])


def matrix(name):
    fields = meta["base_model.model.lm_head.lora_" + name + ".weight"]
    l, r = fields["data_offsets"]
    return np.frombuffer(raw[start + l:start + r], "<f4").reshape(fields["shape"])


a, b = matrix("A"), matrix("B")
assert a.shape == (8, 2560) and b.shape == (151936, 8)
reference = b @ (a @ ((np.arange(2560, dtype=np.float32) % 17 - 8) / 8))
initial = (np.arange(151936, dtype=np.float32) % 7 - 3) / 4
with tempfile.TemporaryDirectory() as work:
    exe = str(Path(work) / "check")
    subprocess.run(["g++", "-std=c++17", "-O3", "-x", "c++", "-",
                    "-I", str(Path(__file__).parent), "-o", exe], text=True, check=True, input=r"""
#include "output-lora.h"
#include <iostream>
#include <iterator>
int main() {
    std::vector<unsigned char> data(std::istreambuf_iterator<char>{std::cin},{});
    shinkei::output_lora adapter(data.data(), data.size());
    std::vector<float> x(2560), scores(151936);
    for (int j=0;j<2560;j++) x[j]=(j%17-8)/8.0f;
    for (float scale:{0.f,0.5f,1.f}) {
        for (int k=0;k<151936;k++) scores[k]=(k%7-3)/4.0f;
        adapter.add(x.data(),scores.data(),scale);
        std::cout.write(reinterpret_cast<const char *>(scores.data()),scores.size()*sizeof(float));
    }
}
""")
    out = np.frombuffer(subprocess.check_output([exe], input=raw), "<f4").reshape(3, -1)

np.testing.assert_array_equal(initial, out[0])
for i, level in enumerate((0.5, 1.0), 1):
    expected = initial + level * reference
    np.testing.assert_allclose(out[i], expected, atol=2e-4)
    print("scale", level, "max error", abs(out[i] - expected).max())
print("PASS: original scores at zero, correct scaling at 0.5 and 1")
