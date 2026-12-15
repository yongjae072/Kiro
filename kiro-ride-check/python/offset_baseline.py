"""Post-hoc offset baseline (added 14 Dec, report section 5).
Run:  python kiro-ride-check/python/offset_baseline.py  (needs requirements.txt installed)
Offset = mean(true - plain sum) over S1+S2 sets with a result; S3 is not used to set it."""
import importlib.util, joblib, json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("t4", "4_train.py")
t4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t4)
tr, te = t4.load_frames(["S1", "S2"]), t4.load_frames(["S3"])
btr = t4.method_results(tr, None, None)
ok = btr[btr.status == "RESULT"]
c = float((ok.true_cm - ok.h).mean())
print(f"offset from {len(ok)} training sets: {c:.2f} cm")
b = t4.method_results(te, None, None)
off = b.copy(); off["h"] = off.h + c; off["abs_err"] = (off.h - off.true_cm).abs()
res = {"baseline": b, "offset": off,
       "first(linear)": t4.method_results(te, joblib.load("height_model_linear.joblib"), None),
       "final": t4.method_results(te, joblib.load("height_model.joblib"), None)}
out = []; ids = t4.mae_table(res, out, "S3 with offset baseline")
t4.compare_stats(off, res["final"], ids, out, "final vs offset")
th = json.load(open("thresholds.json"))
for k in ["offset", "final"]:
    t4.decision_summary(t4.decision_table(res[k], th["green_p"], th["red_p"]), k, out)
print("\n".join(out))
