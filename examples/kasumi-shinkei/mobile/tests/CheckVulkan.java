package it.kasumi.shinkei;

import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.List;

// Compare generated IDs and exercise the no-device CPU fallback.
public final class CheckVulkan {
    public static void main(String[] args) throws Exception {
        Bpe tokenizer=new Bpe(new FileInputStream(args[0]));
        int[] prompt=tokenizer.prompt("quanto fa 4+4",true);
        boolean expectGpu=Boolean.parseBoolean(args[1]);
        try (Engine e=new Engine()) {
            List<Integer> cpu=new ArrayList<>(), experiment=new ArrayList<>();
            for (boolean vk:new boolean[]{false,true}) {
                List<Integer> ids=vk ? experiment : cpu;
                e.open(0,5,vk);
                e.run(prompt,32,false,(id,step)->{
                    if(id>=0) ids.add(id);
                    return true;
                });
                long[] c=e.counters();
                System.out.println(e.backend()+"  projections="+c[3]+" vulkan="+c[4]+" tokens="+ids.size());
                if (ids.isEmpty() || (vk && expectGpu ? c[4]!=c[3] : c[4]!=0)) throw new AssertionError();
            }
            if (!cpu.equals(experiment)) throw new AssertionError("Greedy IDs differ");
            System.out.println("PASS");
        }
    }
}
