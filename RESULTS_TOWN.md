# Simulated results in town

20 runs of each test, in the simulator only. The real rover will differ.

| A lap of a town it never trained in | Neural network | Classic method |
|---|---|---|
| Clear | finished 20 of 20, 20 kept in lane | finished 5 of 20, 0 kept in lane |
| Shadows | finished 20 of 20, 20 kept in lane | finished 0 of 20, 0 kept in lane |
| Glare | finished 20 of 20, 20 kept in lane | finished 0 of 20, 0 kept in lane |
| Night | finished 20 of 20, 20 kept in lane | finished 0 of 20, 0 kept in lane |

| 60 minutes in busy traffic, in all four kinds of light | Neural network | Classic method |
|---|---|---|
| People bumped | 0 | 12 |
| Cars bumped | 0 | 44 |
| Laps driven | 21 | 8 |
| Times it gave up | 0 | 5 |

| Someone runs out without looking | Neural network | Classic method |
|---|---|---|
| 100 cm ahead | hit 0 of 20 | hit 0 of 20 |
| 75 cm ahead | hit 0 of 20 | hit 0 of 20 |
| 50 cm ahead | hit 0 of 20 | hit 0 of 20 |
