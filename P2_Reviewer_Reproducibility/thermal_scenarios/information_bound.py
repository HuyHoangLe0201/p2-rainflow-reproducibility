"""Compare fixed and case-informed schedule selection on the frozen library."""
from decimal import Decimal
from pathlib import Path
import json
import sys

here = Path(__file__).resolve().parent
data = json.loads((here / 'result.json').read_bytes())
protocol = json.loads((here / 'protocol.json').read_bytes())
cases = list(protocol['scenarios'])
budget = Decimal(protocol['budget'])
assert [row['digest'] for row in data] == protocol['candidates']
assert all(info['service'] and info['mask'] == 0 for row in data for info in row['checks'].values())

lower = [[max(map(Decimal, row['checks'][case]['lower'])) for case in cases] for row in data]
upper = [[max(map(Decimal, row['checks'][case]['upper'])) for case in cases] for row in data]
assert all(lo <= hi for a, b in zip(lower, upper) for lo, hi in zip(a, b))


def fixed_floor(matrix):
    return min(max(schedule) for schedule in matrix)


def case_informed_floor(matrix):
    return max(min(column) for column in zip(*matrix))


worst = cases.index('mixed_R')
# Disjoint intervals establish the same worst case for every schedule.
assert all(lo[worst] > max(hi[i] for i in range(len(cases)) if i != worst)
           for lo, hi in zip(lower, upper))
fixed = [fixed_floor(table) for table in (lower, upper)]
informed = [case_informed_floor(table) for table in (lower, upper)]
assert fixed == informed and budget < informed[0]
per_case = {
    case: {
        'floor_lower': str(min(x[i] for x in lower)),
        'floor_upper': str(min(x[i] for x in upper)),
        'admitted_with_upper_bound': sum(x[i] <= budget for x in upper),
    }
    for i, case in enumerate(cases)
}
record = dict(budget=str(budget), fixed_floor=list(map(str, fixed)),
              case_informed_floor=list(map(str, informed)), worst_case=cases[worst],
              case_floors=per_case, scope='Five archived fixed action sequences and five prescribed thermal replays')
Path(sys.argv[1]).write_text(json.dumps(record, indent=2)+'\n', encoding='utf8', newline='\n')
print(json.dumps(record))
