package it.kasumi.shinkei;

/** Local heuristic. One complete window per decision, with hysteresis. */
final class Policy {
    static final int AUTO=0;
    private int current=5;
    private int good;

    static String label(int count) {
        switch(count) {
            case AUTO: return "Auto · 4–6";
            case 4: return "Eco · 4";
            case 5: return "Bilanciata · 5";
            case 6: return "Prestazioni · 6";
            default: return count+" thread";
        }
    }

    int choose(int thermal,double speed) {
        int ceiling=thermal<0 || thermal==1 ? 5 : thermal>=2 ? 4 : 6;
        if (current>ceiling) { current=ceiling; good=0; }
        if (speed<=0) return current;
        if (speed<2.5) {
            current=Math.max(4,current-1);
            good=0;
        } else if (current<ceiling && speed>=(current==4 ? 3.0 : 4.0)) {
            if (++good>=2) { current++; good=0; }
        } else good=0;
        return current;
    }
}
