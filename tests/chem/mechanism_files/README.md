# Mechanisms for tests

| File | Content |
| --- | --- |
| `h2o2.yaml` | The reactions of hydrogen and oxygen in GRI-Mech 3.0, with N2. An unchanged copy of `data/h2o2.yaml` in [Cantera](https://cantera.org) 3.2.0, under the license in `LICENSE.cantera.txt`. GRI-Mech 3.0 is by G. P. Smith and others, <http://combustion.berkeley.edu/gri-mech/version30/text30.html> |
| `all_kinds.yaml` | What `tools/mechanism` supports and `h2o2.yaml` does not have. Its numbers are made up |
| `h2o2.hpp`, `all_kinds.hpp` | What the tool writes for them. A test compares them with what it writes today. `h2o2.hpp` has the numbers of `h2o2.yaml`, so the same license belongs to it |
| `h2o2_reference.hpp`, `all_kinds_reference.hpp` | Rates at 40 random states, calculated by Cantera 3.2.0 with `reference.py` |

After a change of the tool, write the headers again:

```bash
python3 tools/mechanism/convert.py tests/chem/mechanism_files/h2o2.yaml --phase ohmech \
  -o tests/chem/mechanism_files/h2o2.hpp
python3 tools/mechanism/convert.py tests/chem/mechanism_files/all_kinds.yaml \
  -o tests/chem/mechanism_files/all_kinds.hpp
```
