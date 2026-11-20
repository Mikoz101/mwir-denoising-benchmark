"""Merge the 532 OpenAlex/arXiv inclusions (included_charted.csv) with the 68 IEEE/Scopus/full-text inclusions
(supp3/flags68.json + meta68.json, charted with the SAME regexes as sr_chart.py on Scopus title+abstract, 12/11)
and apply the manual task_eval re-code (supp3/task_eval_manual.json). -> included_charted_600.csv + stats."""
import json, csv, collections
rows = list(csv.DictReader(open('included_charted.csv', encoding='utf-8-sig')))
for r in rows:
    for k in ['has_abstract','guided','synthetic','real_data','unsup','FR_metrics','NR_metrics','task_eval','code']:
        r[k] = r[k] == 'True'
    r['year'] = int(r['year']); r['src'] = 'openalex/arxiv'
man = json.load(open('supp3/task_eval_manual.json', encoding='utf-8'))
T_old = set(man['existing_532_T'])
for r in rows: r['task_eval'] = int(r['idx']) in T_old
new68 = json.load(open('supp3/new68.json', encoding='utf-8'))
flags = {f[0]: f for f in json.load(open('supp3/flags68.json'))}
meta = {m[0]: m for m in json.load(open('supp3/meta68.json'))}
sc = {r['k']: r['scopus_id'] for r in csv.DictReader(open('supp3/scopus_new_screened.tsv', encoding='utf-8'), delimiter='\t')}
T_new_ids = {sc[str(k)] for k in man['scopus_new_T_k'] if str(k) in sc}
for i, n in enumerate(new68):
    f, m = flags[i], meta[i]
    rows.append(dict(idx=f"new{i}", year=int(m[3]), type='conference' if m[4] == 'C' else 'article', venue=m[5], doi=m[2], title=n['title'],
                     has_abstract=bool(f[1]), tasks=f[2], family=f[3], guided=bool(f[4]) or bool(n.get('rg')), band=f[5],
                     synthetic=bool(f[6]), real_data=bool(f[7]), unsup=bool(f[8]), FR_metrics=bool(f[9]), NR_metrics=bool(f[10]),
                     task_eval=m[1] in T_new_ids, code=bool(f[12]), src=n['src'], scopus_eid=m[1]))
fields = list(rows[-1].keys())
with open('included_charted_600.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def report(R, lab):
    n = len(R); wa = [x for x in R if x['has_abstract']]
    print(f"\n===== {lab}: {n} studies, {len(wa)} with abstract")
    print('by year', sorted(collections.Counter(x['year'] for x in R).items()))
    cnt = lambda f: collections.Counter(v for x in R for v in x[f].split(';')).most_common()
    for f in ['tasks','family','band']: print(f, [(k, v, f"{100*v/n:.0f}%") for k, v in cnt(f)])
    for k in ['guided','synthetic','unsup','FR_metrics','NR_metrics','code']:
        print(f"  {k:<10} {sum(x[k] for x in wa)}/{len(wa)} ({100*sum(x[k] for x in wa)/len(wa):.0f}% of with-abstract)")
    print(f"  task_eval (manual) {sum(x['task_eval'] for x in R)}/{n} ({100*sum(x['task_eval'] for x in R)/n:.1f}%)")
    per = lambda y: '2016-19' if y <= 2019 else '2020-22' if y <= 2022 else '2023-24' if y <= 2024 else '2025-26'
    tab = collections.defaultdict(collections.Counter)
    for x in R:
        for f in x['family'].split(';'): tab[per(x['year'])][f] += 1
    for p in ['2016-19','2020-22','2023-24','2025-26']:
        np_ = sum(1 for x in R if per(x['year']) == p)
        print(f"  {p} n={np_}", {k: f"{v} ({100*v/np_:.0f}%)" for k, v in tab[p].most_common()})
report(rows[:532], 'OLD 532'); report(rows[532:], 'NEW 68'); report(rows, 'ALL 600')
print('\nT new matched', len(T_new_ids), 'of', len(man['scopus_new_T_k']))
