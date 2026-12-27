package it.kasumi.shinkei;

public final class CheckPolicy {
    private static void expect(int got,int wanted) {
        if (got!=wanted) throw new AssertionError(got+" vs "+wanted);
    }

    public static void main(String[] args) {
        Policy p=new Policy();
        expect(p.choose(0,0),5);
        expect(p.choose(0,4.4),5);
        expect(p.choose(0,4.3),6);
        expect(p.choose(1,5.5),5);
        expect(p.choose(2,0),4);
        expect(p.choose(2,4.5),4);
        expect(p.choose(0,4.7),4);
        expect(p.choose(0,4.6),5);
        expect(p.choose(0,0.5),4);
        for (int i=0;i<20;i++) if (p.choose(-1,5.1)>5) throw new AssertionError();
        expect(p.choose(0,4.7),5);
        expect(p.choose(0,4.6),6);
        expect(p.choose(3,5.5),4);
        System.out.println("PASS: thermal limits, rate windows, recovery, unavailable sensor");
    }
}
