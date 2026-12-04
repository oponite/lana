# Lana

**A programming language where *not knowing* is a value.**

In Lana, data is information with no uncertainty. Every ordinary program is a
Lana program where everything is known. Information-aware programs go further:
they compute with what isn't known, and every result can say how sure it is
and why.

```sh
brew install oponite/nitebrews/lana
```

Other options: [Install](docs/guides/INSTALL.md). Background:
[Can uncertainty be programmable?](https://oponite.github.io/data-articles/website/can-uncertainty-be-programmable.html)

## Both branches run

When the condition is unknown, `if` does not guess. It runs both branches and
keeps the weights:

```lana
import "std/core" as core;

let raining = core.distribution([[true, 0.3], [false, 0.7]]);
let commute = 0;
if (raining) { commute = 25; } else { commute = 15; }

print(sample_value(sample(commute)));   // 15 on about 70% of seeds, 25 on the rest
print(commute);                         // does not compile
```

```text
error: print requires resolve(...) or explicit Information matching
```

An uncertain value cannot leak into output by accident. You resolve it,
observe something that settles it, or handle the uncertainty on purpose.

## Ask what knowing is worth

Information theory is part of the language, and it is exact:

```lana
import "std/core" as core;

let weather = joint correlated (forecast, sky) with support: [
    ["rain", "rain", 0.35],
    ["rain", "sun",  0.05],
    ["sun",  "rain", 0.10],
    ["sun",  "sun",  0.50]
];

print(core.mutual_information(weather, ["forecast"], ["sky"]));   // 0.385 bits
let told = observe(weather, {"forecast": "rain"});
print(inspect_information(project(told, "sky"))["support"]);
// sky = rain 0.875, sun 0.125
```

The forecast is worth 0.385 bits about the sky. Once it says rain, rain
becomes 87.5% likely.

## Agents can't act on a guess

An agent is 90% sure `build.log` is scratch output. Lana will not let that
guess delete it:

```lana
if (is_scratch) { write_text("build.log", ""); }
```

```text
error: unresolved Information branches cannot perform effects
```

The program must state its policy. This one acts only when it is nearly
certain, and asks a human otherwise:

```lana
import "std/core" as core;

fn chance(information, wanted) {
    let total = 0;
    for row in inspect_information(information)["support"] {
        if (row["value"] == wanted) { total = total + row["weight"]; }
    }
    return total;
}

fn decide(is_scratch) {
    let sure = chance(is_scratch, true);
    if (sure >= 0.99) { return "delete"; }
    if (sure <= 0.01) { return "keep"; }
    return format("ask a human: {}% sure it is scratch", floor(sure * 100 + 0.5));
}

print(decide(core.distribution([[true, 0.9], [false, 0.1]])));      // ask a human: 90% sure it is scratch
print(decide(core.distribution([[true, 0.999], [false, 0.001]])));  // delete
print(decide(core.distribution([[false, 1.0]])));                   // keep
```

Real actions go further. `std/execution` sends a webhook only with an
authorization that the policy engine issued for that exact plan. Program code
cannot forge or edit one, and every send leaves a durable receipt.

## Your code already works

Ordinary functions run unchanged on uncertain inputs:

```lana
import "std/core" as core;

fn fahrenheit(c) { return c * 9 / 5 + 32; }

print(fahrenheit(20));   // 68

let f = fahrenheit(core.distribution([[19, 0.25], [20, 0.5], [21, 0.25]]));
print(resolve(observe(f, possibility([68]))));   // 68
```

| Celsius | Fahrenheit | Weight |
|---|---|---|
| 19 | 66.2 | 0.25 |
| 20 | 68 | 0.5 |
| 21 | 69.8 | 0.25 |

Each result also records where it came from: `derivation(f)` names
`fahrenheit` and the line that produced it.

## Also in the box

- **GPU tensors.** Tensors run on Metal (Apple Silicon) and CUDA (Linux, NVIDIA)
  behind an explicit `gpu` capability, with reverse-mode autodiff and
  training:

  ```lana
  let gpu = grant(capability("gpu"), "use");
  let x = to_device(cast(ones([1024, 1024]), "f32"), "gpu", gpu);
  print(device(matmul(x, x)));   // metal
  ```

- **Evidence and assumptions.** `evidence(value, "north wall thermometer")` and
  `assume(value, "calibrated this week")` attach provenance that `explain`
  and `derivation` report.
- **Learning you can audit.** `std/rules` and `std/trees` learn from data,
  validate on a holdout, save versions, accept counterexamples, and roll back.
- **Quantum information.** Density operators, POVMs, channels, partial traces,
  and separability checks, validated before use.
- **Live programs** that update when observations arrive, and **persistent
  Information** that survives restarts (both below).
- **A self-hosted compiler.** Lana's compiler is written in Lana and rebuilds
  itself byte for byte.

## Persistent Information

Save a Distribution in a dataset, reopen it, and use it as native Information:

```lana
let saved = dataset_snapshot("readings", null);
let rows = dataset_values(saved);
let output = sample_value(sample(rows[0].value));
```

Loading and sampling leave the saved Distribution unchanged. Sampling draws
from the configured random stream; outputs are stored only through an explicit
update. The [complete program](docs/reference/PRODUCT_SURFACE.md#persistent-information)
saves a Distribution, reopens it on later runs, and optionally retains sampled
outputs. Loaded rows are immutable captures; they do not restore a live
subscription. Reuse one loaded array to preserve its shared dependencies. See
the [dataset contract](docs/authority/SPEC.md#dataset-history-calls).

## Live programs

Run `lana live path/to/program.lana` to start a foreground session. The command
prints an opaque process-local handle. A live source calls
`live_register("source", information(possibility([1, 2, 3])))` to retain a
root, and can register pure derived values as well. Session commands are:

```text
inspect <handle> source
observe <handle> source {"possibility":[2,3]}
pause <handle>
observe <handle> source 2
resume <handle>
delete <handle>
quit
```

`load <path.lana|path.labc>` creates another handle. An observation updates
the selected root and affected pure values without rerunning top-level code.
Handles end with the host process. `lana run` remains one-shot.

## More

- [Install](docs/guides/INSTALL.md): Homebrew, or build from source.
- [Integrations](integrations/README.md): JSON callers, MCP hosts, Jupyter, VS Code, and Neovim.
- [Development policy](docs/maintainers/GOVERNANCE.md), [contributing](CONTRIBUTING.md), and the [support matrix](docs/reference/PRODUCT_SUPPORT.md).
