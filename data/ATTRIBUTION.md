# Dataset attribution

The training set is a set of low-poly cat (and cat-adjacent) models from
[Poly Pizza](https://poly.pizza). Each model keeps the licence it was
published under. The table below lists every model used by
`training/cat_models.json`, with the author and source page from the
Poly Pizza API.

The repository does not redistribute the original `.glb` meshes. It ships
`data/cats64.npz`, a derived archive of 64³ signed-distance fields and 32³
RGB volumes produced by `training/prepare_data.py`. The derivatives are
provided under the same licences as their source models.

## Models

| # | Model | Author | Licence |
| ---: | --- | --- | --- |
| 1 | [Cougar](https://poly.pizza/m/1ICRwBHSin7) | Poly by Google | CC-BY 3.0 |
| 2 | [Arabian wildcat](https://poly.pizza/m/1Ys07E47FNX) | Poly by Google | CC-BY 3.0 |
| 3 | [Snow leopard](https://poly.pizza/m/26tTvxyxkPC) | Poly by Google | CC-BY 3.0 |
| 4 | [Cat](https://poly.pizza/m/2f54vbV0In) | Quaternius | CC0 |
| 5 | [Lion](https://poly.pizza/m/3XAJojWxSWz) | Poly by Google | CC-BY 3.0 |
| 6 | [Cat Bread Man](https://poly.pizza/m/3o81yuuC0D) | Crispy_Prawn | CC-BY 3.0 |
| 7 | [Cat](https://poly.pizza/m/4Pp1CY3bC43) | jeremy | CC-BY 3.0 |
| 8 | [Dingus the cat](https://poly.pizza/m/4dXgbKLHD9) | alwayshasbean | CC-BY 3.0 |
| 9 | [Marsey](https://poly.pizza/m/50sLsNkFOa) | marsey | CC-BY 3.0 |
| 10 | [Tiger](https://poly.pizza/m/54KLm0HdFWy) | jeremy | CC-BY 3.0 |
| 11 | [Tiger](https://poly.pizza/m/5A3w06FXUup) | Poly by Google | CC-BY 3.0 |
| 12 | [Cheetah](https://poly.pizza/m/6V3uXmKROCU) | Poly by Google | CC-BY 3.0 |
| 13 | [Cat](https://poly.pizza/m/6dM1J6f6pm9) | Poly by Google | CC-BY 3.0 |
| 14 | [Cat](https://poly.pizza/m/8GJbfM8R1A) | J-Toastie | CC-BY 3.0 |
| 15 | [Ocelot](https://poly.pizza/m/8KQ6ilys4oL) | Poly by Google | CC-BY 3.0 |
| 16 | [Creative Cat](https://poly.pizza/m/9BTHxUNAlvG) | Darwin Yamamoto | CC-BY 3.0 |
| 17 | [Cat](https://poly.pizza/m/DJ9rpAhrh3) | J-Toastie | CC-BY 3.0 |
| 18 | [Cat](https://poly.pizza/m/YvVobPlTlQ) | madtrollstudio | CC-BY 3.0 |
| 19 | [Kitty](https://poly.pizza/m/axMUjC7xwSa) | Corentin Fatus | CC-BY 3.0 |
| 20 | [Robocat](https://poly.pizza/m/d78wyEWCmTC) | Jordan Hill | CC-BY 3.0 |
| 21 | [Kitten](https://poly.pizza/m/dBJgGEu5bHW) | Poly by Google | CC-BY 3.0 |
| 22 | [Bobcat](https://poly.pizza/m/dKDEjAwfh0I) | Poly by Google | CC-BY 3.0 |
| 23 | [Kitten](https://poly.pizza/m/dXyLRVNOalM) | jeremy | CC-BY 3.0 |
| 24 | [Cat](https://poly.pizza/m/dYKICaHpK0c) | Poly by Google | CC-BY 3.0 |
| 25 | [Mindshow Grumpy Cat](https://poly.pizza/m/eG1Y1s88sKq) | Tipatat Chennavasin | CC-BY 3.0 |
| 26 | [Cat in a tree](https://poly.pizza/m/fE0go07oGj0) | Jason Toff | CC-BY 3.0 |
| 27 | [Cat](https://poly.pizza/m/iHOThHjHSr) | MiniPoly | CC-BY 3.0 |
| 28 | [Cat](https://poly.pizza/m/ovFy5UldDq) | elkiotbear | CC-BY 3.0 |
| 29 | [Cat](https://poly.pizza/m/qKICY6xla2) | Quaternius | CC0 |
| 30 | [Hywirl](https://poly.pizza/m/zjr7CmWGER) | Quaternius | CC0 |

## Licence texts

- **CC0 1.0** — <https://creativecommons.org/publicdomain/zero/1.0/>
- **CC BY 3.0** — <https://creativecommons.org/licenses/by/3.0/>

For CC BY models, the attribution above (title, author, source link and
licence) is the credit required by the licence. Changes made for this
project: meshes were normalised into `[-1, 1]³`, sampled, voxelised into
signed-distance fields, and reduced to 32³ colour volumes.
