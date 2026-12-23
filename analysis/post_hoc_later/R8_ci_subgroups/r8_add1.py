"""NCHU_5090_A02-R8-ADD1. Added after the R8 results were seen: W3 minus recording length and minus the constants in the R8-B groups."""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import r8
if __name__ == '__main__':
    r8.r7.preflight(r8.ROOT)
    r8.R, r8.np, r8.pd = r8.r7.R, r8.r7.np, r8.r7.pd
    np, pd, r7 = r8.np, r8.pd, r8.r7
    old = json.loads((HERE.parent / 'r8_result.json').read_text())['sections']['B']
    g, _ = r8.R.replay()
    ids, E, ref = g['ids'], g['E'], g['ref']
    pred = {k: g['pred'][k] for k in ('W3', 'NULL_target_mean', 'NULL_nights123_mean')}
    pred.update(r8.lengths(g, 8))
    gp = pd.read_csv(r8.ROOT / 'outputs/R5B_consecutive_nights/gaps_by_participant.csv')
    st = {p: list(pd.to_datetime(v.sort_values('night_index').start_utc, format='ISO8601')) for p, v in gp.groupby('participant_id')}
    day = lambda a, b: (b - a) / pd.Timedelta(days=1)
    n = np.array([len(E[p]) for p in ids])
    close = np.array([day(st[p][2], st[p][3]) <= 2 for p in ids])
    ref7 = np.array([np.mean([e for e, t in zip(E[p][3:], st[p][3:]) if day(st[p][2], t) <= 7]) if c else np.nan for p, c in zip(ids, close)])
    out = {}
    for tag, m, y in (('main_41', n >= 4, ref), ('ge3_target_nights', n >= 6, ref), ('interval_le2d', close, ref), ('interval_le2d_target_le7d', close, ref7)):
        ix = g['draws'](int(m.sum()))
        e = {k: np.abs(v[m] - y[m]) for k, v in pred.items()}
        if tag != 'main_41':
            for k in e:
                r7.need(abs(e[k].mean() - old[tag]['MAE'][k]['estimate']) < 1e-9, 'R8_REPLAY')
        out[tag] = {'n': int(m.sum()), **{'W3 - ' + k: r7.est(e['W3'] - e[k], ix) for k in e if k != 'W3'}}
    with (HERE / 'r8_add1_result.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump({'order_id': 'NCHU_5090_A02-R8-ADD1', 'note': __doc__, 'results': out}, f, indent=2)
    for t, v in out.items():
        for k, x in v.items():
            print(t, k, x if k == 'n' else '%.1f (%.1f to %.1f)' % (x['estimate'], x['lo'], x['hi']))
