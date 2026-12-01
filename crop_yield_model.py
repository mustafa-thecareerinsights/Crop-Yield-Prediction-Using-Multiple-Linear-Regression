"""Estimate seasonal grain yield with a standardized multiple linear model."""

import argparse
import csv
import json
import re
from pathlib import Path
import math
import random
import statistics

DATA = Path(__file__).with_name("synthetic_crop_data.csv")
FIELDS = ["record_id","rainfall_mm","avg_temperature_c","soil_ph","nitrogen_kg_ha","phosphorus_kg_ha","potassium_kg_ha","irrigation_mm","yield_t_ha"]

def records(path):
    """Reject the whole extract if any row fails its input contract."""
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if set(header) != set(FIELDS) or len(header) != len(FIELDS):
            raise ValueError(f"expected columns {', '.join(FIELDS)}")
        for raw in reader:
            try:
                if None in raw or None in raw.values():
                    raise ValueError("wrong number of fields")
                row = {key: value.strip() for key, value in raw.items()}
                key, item = parse(row)
                if key in seen:
                    raise ValueError(f"duplicate identifier {key}")
                seen.add(key)
                yield item
            except (ValueError, ArithmeticError) as error:
                raise ValueError(f"{path.name}, line {reader.line_num}: {error}") from error
    if not seen:
        raise ValueError("empty dataset")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value, pattern):
    check(re.fullmatch(pattern, value), f"invalid identifier {value!r}")
    return value

def number(value, field, low, high):
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"invalid {field}: {value!r}") from error
    check(low <= result <= high, f"{field} outside [{low}, {high}]: {value!r}")
    return result


def standardize(train, test):
    """Fit location and scale on training rows, then apply the same transform to both sets."""
    columns = list(zip(*train))
    means = [statistics.mean(col) for col in columns]
    scales = [statistics.pstdev(col) or 1.0 for col in columns]
    def transform(rows):
        return [[(v-m)/s for v,m,s in zip(row, means, scales)] for row in rows]
    return transform(train), transform(test), means, scales

FEATURES = FIELDS[1:-1]
BOUNDS = [(0,3000), (0,50), (3,10), (0,400), (0,250), (0,400), (0,2000)]


def parse(row):
    key = identifier(row["record_id"], r"PLT-\d{4}")
    x = [number(row[k], k, *bounds) for k,bounds in zip(FEATURES,BOUNDS)]
    y = number(row["yield_t_ha"], "yield_t_ha", 0, 25)
    return key, (key,x,y)


def solve(matrix, rhs):
    """Solve the small ridge system with partial pivoting and back substitution."""
    n = len(rhs)
    a = [row[:] + [v] for row,v in zip(matrix,rhs)]
    for col in range(n):
        pivot = max(range(col,n), key=lambda i: abs(a[i][col]))
        check(abs(a[pivot][col])>1e-12, "ill-conditioned regression system")
        a[col],a[pivot] = a[pivot],a[col]
        for i in range(col+1,n):
            factor = a[i][col]/a[col][col]
            for j in range(col,n+1):
                a[i][j] -= factor*a[col][j]
    result = [0.0]*n
    for i in reversed(range(n)):
        result[i] = (a[i][-1]-sum(a[i][j]*result[j] for j in range(i+1,n)))/a[i][i]
    return result


def evaluate(path, detail):
    rows = sorted(records(path))
    check(len(rows)>=12, "need at least 12 plot records")
    random.Random(593).shuffle(rows)
    cut = len(rows)//4
    test,train = sorted(rows[:cut]), rows[cut:]
    x,xt,means,scales = standardize([r[1] for r in train],[r[1] for r in test])
    y = [r[2] for r in train]
    intercept = statistics.mean(y)
    columns = list(zip(*x))
    matrix = [[sum(a*b for a,b in zip(c,d)) + (.01*len(y) if i==j else 0)
               for j,d in enumerate(columns)] for i,c in enumerate(columns)]
    weights = solve(matrix,[sum(a*(b-intercept) for a,b in zip(c,y)) for c in columns])
    predictions = [intercept+sum(a*b for a,b in zip(weights,row)) for row in xt]
    actual = [r[2] for r in test]
    errors = [p-y for p,y in zip(predictions,actual)]
    mse = statistics.mean(e*e for e in errors)
    test_mean = statistics.mean(actual)
    ss_total = sum((v-test_mean)**2 for v in actual)
    sse = sum(e*e for e in errors)
    result = {"records":len(rows),"train":len(train),"test":cut,
              "mae_t_ha":statistics.mean(map(abs,errors)),"mse_squared_t_ha":mse,
              "rmse_t_ha":math.sqrt(mse),"r2":1-sse/ss_total if ss_total else None,
              "mean_predicted_minus_actual_t_ha":statistics.mean(errors),
              "baseline_rmse_t_ha":math.sqrt(statistics.mean((intercept-v)**2 for v in actual)),
              "slopes_per_input_unit":dict(zip(FEATURES,[w/s for w,s in zip(weights,scales)])),
              "mean_training_yield":intercept, "training_feature_means":dict(zip(FEATURES,means))}
    pairs = [{"id":r[0],"actual":v,"predicted":p,"error":e}
             for r,v,p,e in zip(test,actual,predictions,errors)]
    result["examples"] = pairs[:3]
    result["largest_error"] = max(pairs,key=lambda r:abs(r["error"]))
    if detail:
        result["predictions"] = pairs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, nargs="?", default=DATA)
    parser.add_argument("--detail", action="store_true", help="include every held-out prediction")
    args = parser.parse_args()
    try:
        result = evaluate(args.csv_path, args.detail)
    except (ValueError, OSError, csv.Error, ArithmeticError) as error:
        parser.exit(2, f"Input or calculation error: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
