# Where the transformer is most / least n-gram-like

Each row is a context: the n−1 tokens an n-gram model conditions on. The score is the mean KL(transformer ‖ n-gram) over every val occurrence of that context, so a low score means that, whatever longer context the transformer saw, it predicted close to the n-gram table. Only contexts with ≥ 30 occurrences are ranked. *Transformer top-3* averages the transformer's top-5 probabilities across occurrences. *n-gram entropy* (nats) shows how spread out the n-gram's prediction is: near 0 means a near-certain next token.


## 2-grams (548 contexts with ≥ 30 occurrences)

### Most n-gram-like (lowest KL)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| ` couldn` | 91 | 0.006 | 0.00 | `'t` 1.00, `` ` `` 0.00, `�` 0.00 | `'t` 1.00, `â` 0.00, `at` 0.00 |
| ` \n` | 480 | 0.007 | 0.02 | `\n` 1.00, ` ` 0.00, ` \n` 0.00 | `\n` 1.00, ` ` 0.00, ` \n` 0.00 |
| ` didn` | 129 | 0.010 | 0.00 | `'t` 1.00, `` ` `` 0.00, `<\|endoftext\|>` 0.00 | `'t` 1.00, `â` 0.00, `at` 0.00 |
| ` upon` | 351 | 0.016 | 0.02 | ` a` 1.00, ` an` 0.00, ` the` 0.00 | ` a` 1.00, ` the` 0.00, ` an` 0.00 |
| ` lots` | 73 | 0.025 | 0.07 | ` of` 0.99, ` and` 0.00, ` more` 0.00 | ` of` 0.99, ` and` 0.00, ` to` 0.00 |
| `One` | 183 | 0.071 | 0.48 | ` day` 0.92, ` night` 0.02, ` sunny` 0.02 | ` day` 0.94, ` morning` 0.02, ` night` 0.01 |
| `Thank` | 51 | 0.080 | 0.24 | ` you` 0.94, `s` 0.05, `fully` 0.00 | ` you` 0.94, `s` 0.06, `,` 0.00 |
| `Let` | 55 | 0.088 | 0.36 | `'s` 0.92, ` me` 0.06, ` go` 0.01 | `'s` 0.95, ` me` 0.03, ` go` 0.01 |
| ` decided` | 161 | 0.108 | 0.43 | ` to` 0.92, ` he` 0.02, ` that` 0.02 | ` to` 0.89, ` he` 0.03, ` that` 0.03 |
| `Once` | 404 | 0.144 | 0.48 | ` upon` 0.87, ` there` 0.11, `,` 0.01 | ` upon` 0.84, ` there` 0.13, `,` 0.02 |
| `From` | 31 | 0.159 | 0.73 | ` that` 0.70, ` then` 0.28, ` the` 0.01 | ` that` 0.76, ` then` 0.22, ` the` 0.00 |
| ` One` | 238 | 0.166 | 0.40 | ` day` 0.94, ` night` 0.01, ` of` 0.01 | ` day` 0.95, ` of` 0.01, ` was` 0.01 |
| `Suddenly` | 45 | 0.170 | 0.52 | `,` 0.92, ` he` 0.02, ` the` 0.02 | `,` 0.90, ` she` 0.02, ` the` 0.02 |
| `Yes` | 49 | 0.198 | 0.68 | `,` 0.88, `!` 0.04, `!"` 0.03 | `,` 0.91, `!` 0.03, `!"` 0.02 |
| ` Suddenly` | 46 | 0.208 | 0.62 | `,` 0.88, ` he` 0.04, ` the` 0.02 | `,` 0.84, ` he` 0.06, ` she` 0.03 |
| `Wow` | 34 | 0.211 | 0.67 | `,` 0.83, `!` 0.09, `!"` 0.07 | `,` 0.83, `!` 0.12, `!"` 0.04 |
| ` Every` | 46 | 0.229 | 1.34 | ` day` 0.68, ` morning` 0.10, ` time` 0.06 | ` day` 0.77, ` morning` 0.12, ` night` 0.02 |
| ` From` | 67 | 0.232 | 0.80 | ` that` 0.67, ` then` 0.30, ` now` 0.01 | ` that` 0.73, ` then` 0.23, ` the` 0.01 |
| ` â` | 66 | 0.253 | 0.19 | `€` 0.95, `€�` 0.05, `€™` 0.00 | `€` 0.92, `€�` 0.08, `€™` 0.00 |
| ` years` | 37 | 0.267 | 0.36 | ` old` 0.94, `.` 0.02, ` and` 0.01 | ` old` 0.94, ` to` 0.02, ` and` 0.01 |

### Most n-gram-like among uncertain contexts (n-gram entropy ≥ 1 nats; 524 contexts)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| ` Every` | 46 | 0.229 | 1.34 | ` day` 0.68, ` morning` 0.10, ` time` 0.06 | ` day` 0.77, ` morning` 0.12, ` night` 0.02 |
| `No` | 47 | 0.299 | 1.03 | `,` 0.84, `!` 0.04, ` problem` 0.01 | `,` 0.86, `!` 0.03, ` way` 0.02 |
| `Can` | 31 | 0.304 | 1.05 | ` I` 0.51, ` we` 0.34, ` you` 0.13 | ` I` 0.52, ` we` 0.31, ` you` 0.15 |
| ` want` | 154 | 0.352 | 1.28 | ` to` 0.80, ` the` 0.02, ` it` 0.02 | ` to` 0.84, ` the` 0.03, ` it` 0.02 |
| ` through` | 36 | 0.360 | 1.36 | ` the` 0.76, ` a` 0.05, ` it` 0.03 | ` the` 0.80, ` his` 0.04, ` a` 0.03 |
| `Look` | 38 | 0.362 | 1.31 | `,` 0.70, ` at` 0.14, ` what` 0.04 | `,` 0.63, ` at` 0.20, ` what` 0.05 |
| ` goodbye` | 34 | 0.368 | 1.49 | ` to` 0.47, ` and` 0.21, `.` 0.20 | ` to` 0.55, `.` 0.17, ` and` 0.13 |
| ` started` | 174 | 0.385 | 1.60 | ` to` 0.78, ` walking` 0.02, ` running` 0.02 | ` to` 0.83, ` walking` 0.01, ` playing` 0.01 |
| ` proud` | 78 | 0.407 | 1.29 | ` of` 0.68, `.` 0.12, ` that` 0.06 | ` of` 0.62, `.` 0.10, ` that` 0.10 |
| `<\|endoftext\|>` | 577 | 0.430 | 1.66 | `Once` 0.67, `One` 0.06, `Lily` 0.05 | `Once` 0.66, `One` 0.06, `Lily` 0.03 |
| ` noticed` | 37 | 0.443 | 2.27 | ` a` 0.28, ` that` 0.23, ` something` 0.20 | ` something` 0.24, ` that` 0.22, ` a` 0.21 |
| ` smiled` | 232 | 0.471 | 1.49 | ` and` 0.58, `.` 0.21, `,` 0.05 | ` and` 0.55, `.` 0.19, `,` 0.08 |
| ` excited` | 160 | 0.477 | 2.19 | ` to` 0.25, `.` 0.23, ` and` 0.18 | ` and` 0.21, ` to` 0.20, `.` 0.20 |
| ` full` | 30 | 0.485 | 1.10 | ` of` 0.75, `.` 0.11, ` and` 0.06 | ` of` 0.72, `.` 0.15, ` and` 0.05 |
| ` each` | 99 | 0.502 | 1.27 | ` other` 0.82, ` a` 0.02, ` day` 0.02 | ` other` 0.88, ` one` 0.01, ` of` 0.01 |
| ` laughed` | 86 | 0.508 | 1.70 | ` and` 0.55, `.` 0.20, `,` 0.04 | ` and` 0.55, `.` 0.17, ` as` 0.09 |
| `What` | 40 | 0.559 | 2.45 | ` is` 0.25, ` are` 0.21, `'s` 0.17 | ` is` 0.32, ` are` 0.27, `'s` 0.12 |
| ` liked` | 124 | 0.568 | 1.60 | ` to` 0.72, ` the` 0.09, ` it` 0.03 | ` to` 0.77, ` the` 0.08, ` it` 0.04 |
| ` nodded` | 38 | 0.575 | 1.63 | ` and` 0.44, `.` 0.33, `,` 0.05 | ` and` 0.42, `.` 0.29, `,` 0.09 |
| ` lesson` | 36 | 0.611 | 2.11 | `.` 0.44, ` that` 0.18, ` and` 0.11 | `.` 0.45, ` and` 0.19, ` that` 0.12 |

### Least n-gram-like (highest KL)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| ` another` | 32 | 3.767 | 5.53 | ` day` 0.08, ` one` 0.06, `.` 0.05 | ` fountain` 0.15, ` day` 0.06, ` box` 0.04 |
| `am` | 32 | 3.686 | 3.86 | `ent` 0.13, `ber` 0.09, `b` 0.07 | `i` 0.13, `ma` 0.11, `as` 0.08 |
| `u` | 63 | 3.476 | 3.88 | `be` 0.08, `es` 0.06, `age` 0.06 | `x` 0.13, `zy` 0.13, `ry` 0.12 |
| `el` | 34 | 3.388 | 4.45 | `.` 0.13, `come` 0.09, `ed` 0.05 | `.` 0.10, `i` 0.05, `come` 0.05 |
| ` the` | 4390 | 3.373 | 6.34 | ` park` 0.04, ` little` 0.02, ` sky` 0.01 | ` park` 0.04, ` sky` 0.02, ` little` 0.01 |
| `r` | 54 | 3.371 | 4.37 | `on` 0.05, `ight` 0.05, `ue` 0.05 | `iger` 0.09, `ight` 0.07, `.` 0.07 |
| `l` | 51 | 3.309 | 4.27 | `ane` 0.05, `b` 0.05, `ass` 0.05 | `s` 0.09, `au` 0.08, `oe` 0.08 |
| ` The` | 594 | 3.266 | 5.65 | ` little` 0.06, ` bird` 0.04, ` end` 0.04 | ` little` 0.05, ` dog` 0.05, ` bird` 0.04 |
| `w` | 31 | 3.201 | 3.86 | `een` 0.11, `as` 0.09, `eb` 0.09 | `eb` 0.10, `alk` 0.10, `hile` 0.09 |
| `o` | 63 | 3.152 | 4.71 | `.` 0.08, `cer` 0.04, ` was` 0.03 | `ors` 0.07, `.` 0.07, ` and` 0.04 |
| `a` | 66 | 3.145 | 4.59 | `.` 0.09, ` was` 0.07, ` and` 0.04 | `bbit` 0.08, `h` 0.07, `e` 0.06 |
| `n` | 44 | 3.108 | 3.74 | `'t` 0.22, `ger` 0.06, `am` 0.06 | `'t` 0.21, `ies` 0.12, `ger` 0.12 |
| `f` | 46 | 3.032 | 4.06 | `fe` 0.09, `.` 0.07, `l` 0.06 | `.` 0.13, `it` 0.08, `,` 0.07 |
| `t` | 76 | 3.016 | 5.00 | `.` 0.08, `ress` 0.05, `ain` 0.05 | `ons` 0.05, `.` 0.05, `ain` 0.04 |
| `b` | 47 | 2.969 | 4.18 | `ul` 0.07, `.` 0.06, `s` 0.05 | `ul` 0.19, `oo` 0.09, `s` 0.08 |
| `i` | 65 | 2.954 | 4.31 | `.` 0.07, `ately` 0.05, `ves` 0.05 | `.` 0.09, `ves` 0.08, `um` 0.06 |
| ` M` | 38 | 2.919 | 3.78 | `im` 0.08, `illie` 0.07, `iss` 0.06 | `ir` 0.25, `iss` 0.12, `am` 0.09 |
| ` L` | 39 | 2.917 | 3.68 | `illy` 0.10, `iz` 0.07, `ater` 0.06 | `ul` 0.11, `ou` 0.10, `illy` 0.09 |
| ` my` | 101 | 2.917 | 5.79 | ` friend` 0.06, ` car` 0.03, ` best` 0.03 | ` friend` 0.08, ` plane` 0.04, ` doll` 0.03 |
| `e` | 80 | 2.915 | 4.49 | `.` 0.14, ` and` 0.06, `,` 0.04 | `.` 0.13, `ath` 0.06, `al` 0.06 |


## 3-grams (479 contexts with ≥ 30 occurrences)

### Most n-gram-like (lowest KL)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| `." \n` | 45 | 0.005 | 0.01 | `\n` 1.00, ` ` 0.00, ` The` 0.00 | `\n` 1.00, ` ` 0.00, ` \n` 0.00 |
| `. \n` | 349 | 0.008 | 0.02 | `\n` 1.00, ` ` 0.00, ` \n` 0.00 | `\n` 1.00, ` ` 0.00, ` \n` 0.00 |
| `, â` | 51 | 0.009 | 0.00 | `€` 1.00, `€™` 0.00, `€�` 0.00 | `€` 1.00, `€�` 0.00, `€™` 0.00 |
| `Once upon` | 348 | 0.020 | 0.00 | ` a` 1.00, ` time` 0.00, ` there` 0.00 | ` a` 1.00, ` the` 0.00, ` an` 0.00 |
| `.\n` | 1422 | 0.024 | 0.08 | `\n` 0.99, `"` 0.00, `The` 0.00 | `\n` 0.99, `"` 0.00, `The` 0.00 |
| `!"\n` | 98 | 0.027 | 0.15 | `\n` 0.98, `The` 0.00, `John` 0.00 | `\n` 0.99, `The` 0.00, `Bob` 0.00 |
| ` From that` | 44 | 0.029 | 0.08 | ` day` 0.99, ` moment` 0.01, ` night` 0.00 | ` day` 0.99, ` moment` 0.01, ` night` 0.00 |
| ` three years` | 32 | 0.029 | 0.01 | ` old` 1.00, ` and` 0.00, `.` 0.00 | ` old` 0.99, ` ag` 0.00, `.` 0.00 |
| `<\|endoftext\|>One` | 40 | 0.032 | 0.43 | ` day` 0.93, ` sunny` 0.02, ` morning` 0.02 | ` day` 0.95, ` morning` 0.02, ` sunny` 0.01 |
| `!\n` | 62 | 0.032 | 0.14 | `\n` 0.98, `The` 0.00, ` ` 0.00 | `\n` 0.99, `He` 0.00, `The` 0.00 |
| `."\n` | 207 | 0.041 | 0.07 | `\n` 0.99, `The` 0.00, ` ` 0.00 | `\n` 0.99, ` ` 0.00, `The` 0.00 |
| ` "Let` | 37 | 0.047 | 0.32 | `'s` 0.93, ` me` 0.05, `â` 0.01 | `'s` 0.97, ` me` 0.03, `â` 0.00 |
| `Once there` | 49 | 0.050 | 0.17 | ` was` 0.97, ` were` 0.03, ` lived` 0.00 | ` was` 0.93, ` were` 0.04, ` lived` 0.03 |
| `?"\n` | 70 | 0.050 | 0.16 | `\n` 0.98, `The` 0.01, `"` 0.00 | `\n` 0.99, `Sam` 0.00, `"` 0.00 |
| ` time there` | 75 | 0.070 | 0.44 | ` was` 0.88, ` were` 0.08, ` lived` 0.03 | ` was` 0.83, ` lived` 0.11, ` were` 0.06 |
| `\nOne` | 143 | 0.079 | 0.43 | ` day` 0.93, ` night` 0.02, ` sunny` 0.02 | ` day` 0.94, ` morning` 0.02, ` night` 0.02 |
| ` "Thank` | 42 | 0.088 | 0.22 | ` you` 0.95, `s` 0.05, ` You` 0.00 | ` you` 0.94, `s` 0.06, `,` 0.00 |
| `!<\|endoftext\|>` | 50 | 0.092 | 1.42 | `Once` 0.75, `One` 0.07, `John` 0.02 | `Once` 0.71, `One` 0.06, `John` 0.03 |
| `<\|endoftext\|>Once` | 400 | 0.102 | 0.39 | ` upon` 0.88, ` there` 0.11, `,` 0.01 | ` upon` 0.85, ` there` 0.13, `,` 0.02 |
| ` upon a` | 348 | 0.110 | 0.06 | ` time` 0.99, ` big` 0.00, ` small` 0.00 | ` time` 0.98, ` big` 0.00, ` little` 0.00 |

### Most n-gram-like among uncertain contexts (n-gram entropy ≥ 1 nats; 434 contexts)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| `!<\|endoftext\|>` | 50 | 0.092 | 1.42 | `Once` 0.75, `One` 0.07, `John` 0.02 | `Once` 0.71, `One` 0.06, `John` 0.03 |
| `<\|endoftext\|>Lily` | 31 | 0.115 | 1.12 | ` and` 0.68, ` was` 0.12, ` liked` 0.12 | ` and` 0.77, ` was` 0.08, ` liked` 0.07 |
| ` years old` | 35 | 0.200 | 1.12 | ` and` 0.56, `.` 0.28, `,` 0.13 | ` and` 0.68, `.` 0.17, `,` 0.12 |
| ` went back` | 36 | 0.210 | 1.15 | ` to` 0.68, ` home` 0.15, ` inside` 0.08 | ` to` 0.68, ` home` 0.17, ` inside` 0.07 |
| `. Every` | 45 | 0.238 | 1.32 | ` day` 0.68, ` morning` 0.10, ` time` 0.06 | ` day` 0.78, ` morning` 0.12, ` night` 0.02 |
| ` so excited` | 85 | 0.260 | 2.20 | ` to` 0.23, `.` 0.16, `!` 0.15 | ` and` 0.19, ` to` 0.17, `.` 0.13 |
| ` so happy` | 133 | 0.300 | 2.21 | ` and` 0.24, ` that` 0.18, ` to` 0.18 | ` and` 0.24, ` that` 0.22, ` to` 0.17 |
| ` I want` | 31 | 0.351 | 1.35 | ` to` 0.76, ` it` 0.04, ` you` 0.03 | ` to` 0.83, ` it` 0.02, ` the` 0.02 |
| ` put it` | 34 | 0.351 | 1.87 | ` in` 0.40, ` on` 0.31, ` back` 0.10 | ` in` 0.39, ` on` 0.34, ` back` 0.07 |
| ` he wanted` | 35 | 0.388 | 1.05 | ` to` 0.80, `.` 0.07, ` it` 0.02 | ` to` 0.77, `.` 0.08, ` a` 0.02 |
| ` very sad` | 35 | 0.390 | 1.49 | `.` 0.42, ` and` 0.38, ` because` 0.07 | `.` 0.48, ` and` 0.38, `,` 0.05 |
| `Thank you` | 49 | 0.392 | 1.36 | `,` 0.66, ` for` 0.17, `!"` 0.03 | `,` 0.74, ` for` 0.14, `!` 0.02 |
| ` They learned` | 30 | 0.407 | 1.65 | ` that` 0.40, ` to` 0.21, ` a` 0.17 | ` that` 0.43, ` to` 0.27, ` their` 0.13 |
| ` ran away` | 31 | 0.428 | 1.86 | `.` 0.51, ` from` 0.12, `,` 0.08 | `.` 0.59, `,` 0.11, ` with` 0.06 |
| ` and smiled` | 34 | 0.444 | 1.27 | `.` 0.75, ` at` 0.05, `,` 0.04 | `.` 0.63, ` as` 0.09, `,` 0.07 |
| `.<\|endoftext\|>` | 493 | 0.445 | 1.64 | `Once` 0.67, `One` 0.06, `Lily` 0.06 | `Once` 0.67, `One` 0.06, `Lily` 0.03 |
| ` was sad` | 38 | 0.448 | 1.94 | ` and` 0.29, `.` 0.22, ` because` 0.17 | `.` 0.26, ` and` 0.22, ` because` 0.17 |
| ` Lily said` | 39 | 0.453 | 1.14 | `.` 0.64, `,` 0.26, ` to` 0.01 | `.` 0.78, `,` 0.14, ` to` 0.02 |
| ` was happy` | 84 | 0.454 | 2.23 | ` to` 0.27, ` and` 0.20, `.` 0.14 | ` to` 0.29, ` and` 0.20, `.` 0.13 |
| ` â€` | 60 | 0.461 | 1.53 | `œ` 0.55, `œI` 0.15, `œYes` 0.06 | `œ` 0.51, `œI` 0.22, `œLetâ` 0.09 |

### Least n-gram-like (highest KL)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| ` took the` | 30 | 3.877 | 6.11 | ` ball` 0.02, ` bird` 0.02, ` toy` 0.02 | ` ball` 0.09, ` hat` 0.08, ` towel` 0.03 |
| ` up the` | 41 | 3.526 | 5.57 | ` mess` 0.06, ` hill` 0.06, ` ladder` 0.05 | ` ladder` 0.09, ` tree` 0.06, ` blocks` 0.05 |
| `. The` | 530 | 3.302 | 5.68 | ` little` 0.05, ` end` 0.05, ` bird` 0.04 | ` dog` 0.05, ` little` 0.05, ` bird` 0.04 |
| ` put the` | 35 | 3.295 | 6.16 | ` pieces` 0.02, ` key` 0.02, ` box` 0.02 | ` batter` 0.06, ` switch` 0.04, ` box` 0.03 |
| ` that the` | 68 | 3.231 | 6.46 | ` little` 0.02, ` bird` 0.02, ` dog` 0.02 | ` bird` 0.05, ` little` 0.02, ` mask` 0.02 |
| `, the` | 232 | 3.183 | 5.85 | ` little` 0.08, ` bird` 0.03, ` girl` 0.03 | ` little` 0.08, ` bird` 0.03, ` boy` 0.02 |
| ` but the` | 34 | 3.155 | 5.87 | ` dog` 0.04, ` little` 0.04, ` bird` 0.03 | ` dog` 0.09, ` cat` 0.08, ` man` 0.05 |
| ` thanked the` | 40 | 3.120 | 5.15 | ` man` 0.07, ` old` 0.06, ` little` 0.05 | ` man` 0.06, ` fox` 0.06, ` old` 0.05 |
| ` of the` | 188 | 3.087 | 5.77 | ` story` 0.09, ` day` 0.06, ` tree` 0.02 | ` story` 0.10, ` day` 0.04, ` water` 0.02 |
| ` with the` | 102 | 3.080 | 6.13 | ` ball` 0.05, ` other` 0.03, ` toy` 0.02 | ` ball` 0.08, ` blocks` 0.04, ` toys` 0.02 |
| ` for the` | 71 | 3.009 | 6.19 | ` rest` 0.03, ` bird` 0.03, ` little` 0.03 | ` bird` 0.03, ` little` 0.02, ` cat` 0.02 |
| ` the big` | 38 | 2.918 | 5.14 | `,` 0.08, ` tree` 0.07, ` dog` 0.05 | ` tree` 0.08, `,` 0.06, ` boy` 0.04 |
| ` at the` | 111 | 2.828 | 5.69 | ` park` 0.10, ` sky` 0.04, ` beach` 0.03 | ` park` 0.08, ` beach` 0.06, ` sky` 0.04 |
| ` like the` | 33 | 2.822 | 6.01 | ` other` 0.04, ` big` 0.02, ` bird` 0.02 | ` clock` 0.04, ` cake` 0.03, ` bow` 0.03 |
| `\nThe` | 383 | 2.697 | 5.00 | ` little` 0.13, ` next` 0.04, ` girl` 0.04 | ` little` 0.12, ` boy` 0.04, ` next` 0.04 |
| ` saw the` | 51 | 2.635 | 6.18 | ` mess` 0.04, ` big` 0.03, ` broken` 0.02 | ` cake` 0.04, ` dog` 0.03, ` big` 0.03 |
| ` and the` | 225 | 2.450 | 6.09 | ` little` 0.05, ` bird` 0.02, ` sun` 0.02 | ` little` 0.05, ` boy` 0.03, ` birds` 0.02 |
| ` home,` | 39 | 2.445 | 3.97 | ` she` 0.11, ` Lily` 0.10, ` he` 0.08 | ` he` 0.21, ` feeling` 0.06, ` his` 0.06 |
| ` to the` | 412 | 2.390 | 5.29 | ` park` 0.14, ` store` 0.04, ` kitchen` 0.03 | ` park` 0.14, ` store` 0.05, ` kitchen` 0.02 |
| ` into the` | 58 | 2.321 | 4.73 | ` sky` 0.08, ` room` 0.08, ` water` 0.08 | ` sky` 0.12, ` water` 0.09, ` hole` 0.07 |


## 4-grams (168 contexts with ≥ 30 occurrences)

### Most n-gram-like (lowest KL)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| `Once there was` | 46 | 0.012 | 0.17 | ` a` 0.96, ` an` 0.03, ` two` 0.00 | ` a` 0.97, ` an` 0.03, ` two` 0.00 |
| ` says.\n` | 42 | 0.013 | 0.00 | `\n` 1.00, `The` 0.00, ` ` 0.00 | `\n` 1.00, `"` 0.00, `They` 0.00 |
| ` said.\n` | 88 | 0.014 | 0.06 | `\n` 0.99, `"` 0.00, `The` 0.00 | `\n` 1.00, `"` 0.00, `â` 0.00 |
| ` time there was` | 68 | 0.014 | 0.18 | ` a` 0.96, ` an` 0.04, ` little` 0.00 | ` a` 0.96, ` an` 0.04, ` two` 0.00 |
| ` said, â` | 35 | 0.015 | 0.00 | `€` 1.00, `€™` 0.00, `€�` 0.00 | `€` 1.00, `€�` 0.00, `€™` 0.00 |
| ` it.\n` | 54 | 0.019 | 0.08 | `\n` 0.99, ` ` 0.00, `The` 0.00 | `\n` 0.99, `He` 0.00, `The` 0.00 |
| `<\|endoftext\|>Once upon` | 348 | 0.020 | 0.00 | ` a` 1.00, ` time` 0.00, ` there` 0.00 | ` a` 1.00, ` the` 0.00, ` an` 0.00 |
| `. From that` | 39 | 0.032 | 0.08 | ` day` 0.99, ` moment` 0.01, ` night` 0.00 | ` day` 0.99, ` moment` 0.01, ` night` 0.00 |
| `.<\|endoftext\|>One` | 37 | 0.035 | 0.40 | ` day` 0.93, ` sunny` 0.02, ` morning` 0.02 | ` day` 0.95, ` morning` 0.02, ` sunny` 0.01 |
| ` asked.\n` | 30 | 0.039 | 0.09 | `\n` 0.99, `"` 0.00, `The` 0.00 | `\n` 0.99, `"` 0.01, `â` 0.00 |
| `!<\|endoftext\|>Once` | 38 | 0.043 | 0.55 | ` upon` 0.80, ` there` 0.18, `,` 0.01 | ` upon` 0.77, ` there` 0.21, `,` 0.02 |
| `<\|endoftext\|>Once there` | 49 | 0.057 | 0.15 | ` was` 0.97, ` were` 0.03, ` lived` 0.00 | ` was` 0.93, ` were` 0.04, ` lived` 0.03 |
| ` From that day` | 42 | 0.057 | 0.24 | ` on` 0.95, ` forward` 0.03, `,` 0.01 | ` on` 0.97, ` forward` 0.02, `,` 0.00 |
| ` that day on` | 61 | 0.073 | 0.28 | `,` 0.95, `wards` 0.02, `ward` 0.01 | `,` 0.96, `wards` 0.01, ` the` 0.01 |
| ` a time,` | 271 | 0.074 | 0.30 | ` there` 0.94, ` in` 0.03, ` a` 0.02 | ` there` 0.92, ` in` 0.05, ` a` 0.03 |
| ` a time there` | 75 | 0.076 | 0.43 | ` was` 0.88, ` were` 0.08, ` lived` 0.03 | ` was` 0.83, ` lived` 0.11, ` were` 0.06 |
| `\n\nOne` | 124 | 0.080 | 0.43 | ` day` 0.93, ` night` 0.02, ` sunny` 0.02 | ` day` 0.94, ` morning` 0.02, ` night` 0.01 |
| `, "Thank` | 36 | 0.083 | 0.20 | ` you` 0.95, `s` 0.05, ` good` 0.00 | ` you` 0.94, `s` 0.05, `,` 0.00 |
| ` time, there` | 250 | 0.093 | 0.24 | ` was` 0.95, ` were` 0.04, ` lived` 0.02 | ` was` 0.90, ` lived` 0.06, ` were` 0.04 |
| `<\|endoftext\|>One day` | 38 | 0.104 | 0.42 | `,` 0.93, ` a` 0.02, ` there` 0.02 | `,` 0.93, ` a` 0.01, ` there` 0.01 |

### Most n-gram-like among uncertain contexts (n-gram entropy ≥ 1 nats; 131 contexts)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| ` three years old` | 32 | 0.192 | 1.10 | ` and` 0.56, `.` 0.28, `,` 0.13 | ` and` 0.69, `.` 0.16, `,` 0.12 |
| ` was a little` | 182 | 0.212 | 1.57 | ` girl` 0.63, ` boy` 0.21, ` bird` 0.02 | ` girl` 0.65, ` boy` 0.22, ` bird` 0.01 |
| ` was so happy` | 111 | 0.255 | 2.13 | ` and` 0.25, ` that` 0.19, ` to` 0.18 | ` and` 0.25, ` that` 0.24, ` to` 0.18 |
| ` was so excited` | 76 | 0.261 | 2.17 | ` to` 0.23, `.` 0.16, `!` 0.15 | ` and` 0.19, ` to` 0.16, `.` 0.14 |
| ` She loved to` | 50 | 0.277 | 2.64 | ` play` 0.51, ` eat` 0.06, ` draw` 0.04 | ` play` 0.56, ` eat` 0.05, ` draw` 0.04 |
| `, a little` | 34 | 0.305 | 1.92 | ` girl` 0.49, ` boy` 0.25, ` bird` 0.09 | ` girl` 0.42, ` boy` 0.34, ` bird` 0.07 |
| ` there was a` | 367 | 0.318 | 3.35 | ` little` 0.45, ` boy` 0.06, ` big` 0.05 | ` little` 0.36, ` boy` 0.08, ` girl` 0.06 |
| ` Lily. She` | 67 | 0.321 | 1.36 | ` loved` 0.68, ` had` 0.14, ` was` 0.06 | ` loved` 0.64, ` had` 0.17, ` was` 0.05 |
| ` "Thank you` | 40 | 0.326 | 1.39 | `,` 0.64, ` for` 0.19, `!"` 0.03 | `,` 0.73, ` for` 0.16, `!"` 0.03 |
| ` end.<\|endoftext\|>` | 50 | 0.338 | 1.30 | `Once` 0.77, `One` 0.04, `Lily` 0.04 | `Once` 0.75, `One` 0.05, `John` 0.01 |
| `, he saw` | 33 | 0.366 | 1.67 | ` a` 0.61, ` something` 0.10, ` that` 0.08 | ` a` 0.58, ` something` 0.09, ` his` 0.06 |
| ` was very happy` | 43 | 0.391 | 1.87 | `.` 0.34, ` and` 0.33, ` to` 0.11 | ` and` 0.32, `.` 0.30, ` to` 0.14 |
| ` liked to play` | 34 | 0.402 | 2.08 | ` with` 0.38, ` in` 0.23, ` outside` 0.12 | ` with` 0.42, ` in` 0.25, ` outside` 0.08 |
| ` didn't know` | 34 | 0.409 | 1.71 | ` what` 0.59, ` how` 0.16, ` where` 0.04 | ` what` 0.60, ` how` 0.12, ` why` 0.06 |
| `. They learned` | 30 | 0.413 | 1.65 | ` that` 0.40, ` to` 0.21, ` a` 0.17 | ` that` 0.43, ` to` 0.27, ` their` 0.13 |
| ` loved to play` | 60 | 0.429 | 1.92 | ` with` 0.38, ` outside` 0.30, ` in` 0.11 | ` outside` 0.43, ` with` 0.30, ` in` 0.12 |
| ` on the ground` | 36 | 0.443 | 1.10 | `.` 0.73, ` and` 0.15, `,` 0.04 | `.` 0.67, ` and` 0.17, `,` 0.08 |
| ` day, Lily` | 31 | 0.466 | 2.34 | `'s` 0.37, ` went` 0.16, ` and` 0.13 | `'s` 0.41, ` and` 0.17, ` went` 0.16 |
| ` day, a` | 41 | 0.468 | 3.14 | ` little` 0.44, ` big` 0.08, ` boy` 0.06 | ` little` 0.37, ` boy` 0.12, ` girl` 0.03 |
| ` a little girl` | 140 | 0.469 | 1.29 | ` named` 0.70, ` called` 0.08, ` who` 0.08 | ` named` 0.70, ` who` 0.13, ` called` 0.06 |

### Least n-gram-like (highest KL)

| context | val occurrences | mean KL | n-gram entropy | n-gram top-3 | transformer top-3 |
|---|---:|---:|---:|---|---|
| ` day, the` | 43 | 3.418 | 5.27 | ` little` 0.10, ` bird` 0.04, ` girl` 0.04 | ` little` 0.08, ` girl` 0.05, ` duck` 0.04 |
| `, but the` | 30 | 3.057 | 5.83 | ` dog` 0.04, ` little` 0.04, ` bird` 0.03 | ` dog` 0.10, ` cat` 0.09, ` man` 0.06 |
| ` \n\nThe` | 109 | 2.734 | 4.85 | ` little` 0.14, ` end` 0.06, ` next` 0.04 | ` little` 0.15, ` next` 0.03, ` girl` 0.03 |
| `\n\nThe` | 259 | 2.672 | 5.03 | ` little` 0.12, ` next` 0.04, ` girl` 0.04 | ` little` 0.11, ` boy` 0.04, ` next` 0.04 |
| ` ran to the` | 38 | 2.232 | 4.98 | ` kitchen` 0.07, ` door` 0.05, ` house` 0.04 | ` tree` 0.07, ` hole` 0.04, ` swings` 0.03 |
| `Thank you,` | 33 | 2.139 | 4.24 | ` Lily` 0.11, ` mom` 0.09, ` Mom` 0.07 | ` mom` 0.12, ` Mom` 0.11, ` Mommy` 0.08 |
| `?"\n\n` | 67 | 2.124 | 3.15 | `The` 0.18, `"` 0.14, `Lily` 0.13 | `Lily` 0.14, `The` 0.10, `"` 0.09 |
| ` One day,` | 199 | 2.058 | 3.08 | ` she` 0.19, ` they` 0.12, ` he` 0.11 | ` she` 0.18, ` he` 0.12, ` Timmy` 0.09 |
| `."\n\n` | 205 | 2.034 | 3.38 | `Lily` 0.14, `The` 0.13, `They` 0.09 | `Lily` 0.13, `The` 0.09, `"` 0.07 |
| `One day,` | 153 | 1.966 | 3.58 | ` a` 0.19, ` the` 0.12, ` they` 0.08 | ` a` 0.14, ` the` 0.10, ` Lily` 0.07 |
| ` day on,` | 56 | 1.948 | 2.92 | ` Lily` 0.28, ` the` 0.16, ` Timmy` 0.11 | ` Lily` 0.26, ` the` 0.17, ` Timmy` 0.13 |
| ` back to the` | 32 | 1.923 | 4.87 | ` park` 0.15, ` garden` 0.04, ` house` 0.04 | ` park` 0.17, ` garden` 0.05, ` house` 0.04 |
| ` to play with` | 118 | 1.902 | 3.11 | ` her` 0.19, ` his` 0.14, ` the` 0.10 | ` his` 0.14, ` her` 0.13, `.` 0.12 |
| `." \n\n` | 45 | 1.856 | 3.37 | `The` 0.20, `Lily` 0.19, `So` 0.06 | `Lily` 0.19, `The` 0.18, `Her` 0.09 |
| `!"\n\n` | 99 | 1.848 | 3.55 | `The` 0.16, `"` 0.09, `They` 0.09 | `The` 0.16, `"` 0.09, `Lily` 0.05 |
| ` and started to` | 48 | 1.790 | 4.67 | ` cry` 0.16, ` play` 0.07, ` eat` 0.03 | ` cry` 0.10, ` play` 0.06, ` climb` 0.04 |
| `!\n\n` | 60 | 1.708 | 3.58 | `The` 0.27, `He` 0.05, `"` 0.04 | `The` 0.24, `He` 0.10, `One` 0.05 |
| ` the park.` | 79 | 1.632 | 3.01 | ` They` 0.25, ` One` 0.11, ` He` 0.10 | ` They` 0.25, ` One` 0.16, ` He` 0.07 |
| ` to take a` | 30 | 1.611 | 3.16 | ` nap` 0.17, ` closer` 0.16, ` walk` 0.08 | ` closer` 0.23, ` nap` 0.22, ` walk` 0.09 |
| ` the little girl` | 32 | 1.599 | 4.46 | ` was` 0.12, `.` 0.08, ` and` 0.08 | ` was` 0.11, ` and` 0.11, `.` 0.07 |
