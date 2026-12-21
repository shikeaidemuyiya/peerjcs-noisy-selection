# -*- coding: utf-8 -*-
import requests, time
H = {'User-Agent': 'PeerJCS-G0/1.0'}
ids = [1504, 310, 1462, 188, 377, 43, 333, 334, 335, 1369, 41981, 57, 1480, 466, 1501, 40981,
       1487, 1490, 1491, 1492, 1493, 1497, 1498, 1500, 1502, 1503, 1505, 1506, 1507, 1508, 1509,
       1511, 1512, 1513, 1514, 1515, 1516, 1517, 1518, 1519, 1520]
for did in ids:
    try:
        r = requests.get(f'https://www.openml.org/api/v1/json/data/{did}', headers=H, timeout=20)
        if r.status_code != 200:
            continue
        d = r.json()['data_set_description']
        r2 = requests.get(f'https://www.openml.org/api/v1/json/data/qualities/{did}', headers=H, timeout=20)
        q = {it['name']: it['value'] for it in r2.json()['data_qualities']['quality']} if r2.status_code == 200 else {}
        print(f"{did:6d} {d['name'][:30]:30s} v{d['version']} n={q.get('NumberOfInstances','?'):>8} d={q.get('NumberOfFeatures','?'):>5} "
              f"K={q.get('NumberOfClasses','?'):>4} miss={q.get('NumberOfMissingValues','?'):>5} num={q.get('NumberOfNumericFeatures','?'):>4} "
              f"sym={q.get('NumberOfSymbolicFeatures','?'):>3}", flush=True)
    except Exception as e:
        print(did, 'ERR', str(e)[:60])
    time.sleep(0.15)
