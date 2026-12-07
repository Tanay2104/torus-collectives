import argparse
import json

p = argparse.ArgumentParser()
p.add_argument("--dims", type=int, nargs="+", required=True)
p.add_argument("--output", required=True)

args = p.parse_args()

# Convert ints to strings to match your Bash script's ["4", "4"] format
str_dims = [str(d) for d in args.dims]
data = {"logical-dims": str_dims}

with open(args.output, "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
