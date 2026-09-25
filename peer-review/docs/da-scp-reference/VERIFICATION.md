# Verification

Проверено 2026-09-25 в Linux с Python 3.12 и pytest 9.1.1.

```console
$ python3 -m pytest -q -p no:cacheprovider
........................................................................ [ 74%]
.........................                                                [100%]
97 passed in 2.69s
```

Дополнительные smoke checks:

```console
$ python3 -m py_compile da_scp.py example.py tests/test_da_scp.py
$ python3 example.py
primary threshold: 0.55
primary event: all_calls_of_target_sample
path threshold: 0.55
path event: single_random_call
prediction set: [1]
```
