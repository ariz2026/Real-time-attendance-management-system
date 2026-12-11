"""Show or export attendance.

python view_attendance.py                 -> today's attendance
python view_attendance.py --date 04/05/2022
python view_attendance.py --all           -> everything
python view_attendance.py --summary       -> days present per person
"""
import argparse
import csv
from collections import Counter
from datetime import datetime

FILE = 'Attendance.csv'


def read_rows():
    with open(FILE, newline='') as f:
        rows = list(csv.reader(f))
    return rows[1:] if rows else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--date', help='dd/mm/yyyy (default: today)')
    p.add_argument('--all', action='store_true')
    p.add_argument('--summary', action='store_true')
    a = p.parse_args()

    rows = [r for r in read_rows() if r]
    if a.summary:
        days = Counter(r[0] for r in rows)
        for name, n in days.most_common():
            print(f'{name:<30} {n} day(s)')
        return

    if not a.all:
        date = a.date or datetime.now().strftime('%d/%m/%Y')
        rows = [r for r in rows if len(r) >= 3 and r[2] == date]
        print(f'Attendance for {date}: {len(rows)} present')
    for r in rows:
        print(f'{r[0]:<30} {r[1] if len(r) > 1 else "":<10} {r[2] if len(r) > 2 else ""}')


if __name__ == '__main__':
    main()
