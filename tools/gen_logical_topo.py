import argparse
import json

p = argparse.ArgumentParser()
p.add_argument("--dims", type=int, nargs="+", required=True)
p.add_argument("--output", required=True)

args = p.parse_args()

# ASTRA numbers logical dimension strides from the innermost dimension
# (stride 1), while the physical topology generator accepts outermost first.
str_dims = [str(d) for d in reversed(args.dims)]
data = {"logical-dims": str_dims}

with open(args.output, "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
