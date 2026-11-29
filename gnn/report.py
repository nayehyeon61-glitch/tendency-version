"""The table of a score: python report.py <score.json> <tag>. Gains of A over B in % of the 65-channel nRMSE
(+ = A better, the owner's convention) with the 95 % interval of the paired bootstrap over the ICs."""
import json
import sys

js = json.load(open(sys.argv[1]))
L = js["leads"]
ls = [q for q in (0, 2, 4, 6, 9) if q < L]
print(f"test ICs {js['ics']}, leads (days) " + " / ".join(str(q + 1) for q in ls), js.get("setup", ""))
print("\n65-channel nRMSE | z500 RMSE | mean ACC")
iz = js["channels"].index("z500")
for k, e in js["arms"].items():
    if "~" in k:
        continue
    print(f"  {k:44s}", " / ".join(f"{e['nrmse'][q]:.4f}" for q in ls), "|",
          " / ".join(f"{e['rmse'][q][iz]:.1f}" for q in ls), "|", " / ".join(f"{e['acc_mean'][q]:.3f}" for q in ls))
print("\ngain of A over B, % nRMSE [95 % interval]; cells better / worse (65 channels x leads)")
for k, e in js["pairs"].items():
    print(f"  {k:44s}", "  ".join(f"{-100 * e['nrmse_rel'][q]:+.2f} [{-100 * e['nrmse_hi'][q]:+.2f}, "
                                  f"{-100 * e['nrmse_lo'][q]:+.2f}]" for q in ls),
          f" {e['better_cells']} / {e['worse_cells']}")
tag = sys.argv[2] if len(sys.argv) > 2 else None
abl = {k: e for k, e in js["arms"].items() if tag and k.startswith(tag + "~")}
if abl:
    base = js["arms"][tag]["nrmse"]
    print(f"\nablations of {tag}: % worse than the full model (notau = reads off, nowrite, noprior, diagK)")
    for k, e in abl.items():
        print(f"  {k:44s}", " / ".join(f"{100 * (e['nrmse'][q] / base[q] - 1):+.2f}" for q in ls))
