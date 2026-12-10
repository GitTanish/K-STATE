import json
import math

with open('evaluation/results/atomic_ctx20_corrective_full_2026-09-26.json') as f:
    data = json.load(f)

cases = []
for row in data['rows']:
    case_id = row['case_id']
    n_facts = row['n_facts']
    fact_coverage = row['fact_coverage']
    n_anchor_present = sum(1 for f in row['per_fact'] if f['anchor_in_context'])
    n_supported = sum(1 for f in row['per_fact'] if f['state'] == 'supported')
    n_missing = sum(1 for f in row['per_fact'] if f['state'] == 'missing')
    anchor_recall = n_anchor_present / n_facts if n_facts > 0 else 0
    support_rate = n_supported / n_facts if n_facts > 0 else 0
    cases.append({
        'case_id': case_id,
        'n_facts': n_facts,
        'anchor_recall': anchor_recall,
        'support_rate': support_rate,
        'fact_coverage': fact_coverage,
        'n_anchor_present': n_anchor_present,
        'n_supported': n_supported,
        'n_missing': n_missing
    })

n = len(cases)
x = [c['anchor_recall'] for c in cases]
y = [c['support_rate'] for c in cases]

mean_x = sum(x) / n
mean_y = sum(y) / n

cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
std_x = math.sqrt(sum((xi - mean_x)**2 for xi in x) / n)
std_y = math.sqrt(sum((yi - mean_y)**2 for yi in y) / n)

pearson_r = cov / (std_x * std_y) if std_x > 0 and std_y > 0 else 0

y2 = [c['fact_coverage'] for c in cases]
mean_y2 = sum(y2) / n
cov2 = sum((xi - mean_x) * (yi - mean_y2) for xi, yi in zip(x, y2)) / n
std_y2 = math.sqrt(sum((yi - mean_y2)**2 for yi in y2) / n)
pearson_r2 = cov2 / (std_x * std_y2) if std_x > 0 and std_y2 > 0 else 0

facts = []
for row in data['rows']:
    for f in row['per_fact']:
        facts.append({
            'anchor_in_context': 1 if f['anchor_in_context'] else 0,
            'supported': 1 if f['state'] == 'supported' else 0
        })

n_facts = len(facts)
x_f = [f['anchor_in_context'] for f in facts]
y_f = [f['supported'] for f in facts]
mean_xf = sum(x_f) / n_facts
mean_yf = sum(y_f) / n_facts
cov_f = sum((xi - mean_xf) * (yi - mean_yf) for xi, yi in zip(x_f, y_f)) / n_facts
std_xf = math.sqrt(sum((xi - mean_xf)**2 for xi in x_f) / n_facts)
std_yf = math.sqrt(sum((yi - mean_yf)**2 for yi in y_f) / n_facts)
point_biserial = cov_f / (std_xf * std_yf) if std_xf > 0 and std_yf > 0 else 0

print('=== D1b: Retrieval Metric vs Answer Quality Correlation ===')
print(f'N cases: {n}, N facts: {n_facts}')
print()
print('Per-case level (n=44):')
print(f'  Pearson r(anchor_recall, support_rate) = {pearson_r:.4f}')
print(f'  Pearson r(anchor_recall, fact_coverage) = {pearson_r2:.4f}')
print()
print('Per-fact level (n=110):')
print(f'  Point-biserial r(anchor_in_context, supported) = {point_biserial:.4f}')
print()

print('Per-fact cross-tabulation:')
a1s1 = sum(1 for f in facts if f['anchor_in_context']==1 and f['supported']==1)
a1s0 = sum(1 for f in facts if f['anchor_in_context']==1 and f['supported']==0)
a0s1 = sum(1 for f in facts if f['anchor_in_context']==0 and f['supported']==1)
a0s0 = sum(1 for f in facts if f['anchor_in_context']==0 and f['supported']==0)
print(f'  anchor_in_context=1, supported=1: {a1s1}')
print(f'  anchor_in_context=1, supported=0: {a1s0}')
print(f'  anchor_in_context=0, supported=1: {a0s1}')
print(f'  anchor_in_context=0, supported=0: {a0s0}')
print()

n_a1 = sum(1 for f in facts if f['anchor_in_context']==1)
n_a0 = sum(1 for f in facts if f['anchor_in_context']==0)
n_s1_given_a1 = a1s1 / n_a1 if n_a1 > 0 else 0
n_s1_given_a0 = a0s1 / n_a0 if n_a0 > 0 else 0
print(f'P(supported | anchor_in_context) = {n_s1_given_a1:.4f} ({n_a1} facts)')
print(f'P(supported | anchor_absent) = {n_s1_given_a0:.4f} ({n_a0} facts)')
print()

print('Per-case anchor_recall distribution:')
for c in sorted(cases, key=lambda x: x['anchor_recall']):
    print(f'  {c["case_id"]}: anchor_recall={c["anchor_recall"]:.2f}, support_rate={c["support_rate"]:.2f}, n_facts={c["n_facts"]}')
