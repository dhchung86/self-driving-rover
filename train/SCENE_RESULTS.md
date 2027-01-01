# Labelling the scene, on simulated pictures it never learned from

## New pictures of the town it trained in

| Outline score (IoU, 100% is perfect) | Clear | Shadows | Glare | Night |
|---|---|---|---|---|
| Our lane | 96% | 95% | 95% | 96% |
| Cars | 92% | 91% | 86% | 87% |
| People | 92% | 91% | 86% | 85% |
| Cones | 96% | 94% | 94% | 94% |

- Missed a nearby person in 18 of 2100 pictures (0.9%).
- Saw a person who wasn't there in 20 of 386 (5.2%).

## A different town it has never seen

| Outline score (IoU, 100% is perfect) | Clear | Shadows | Glare | Night |
|---|---|---|---|---|
| Our lane | 95% | 95% | 94% | 95% |
| Cars | 93% | 91% | 84% | 87% |
| People | 93% | 91% | 84% | 84% |
| Cones | 96% | 95% | 93% | 94% |

- Missed a nearby person in 21 of 2082 pictures (1.0%).
- Saw a person who wasn't there in 21 of 382 (5.5%).
