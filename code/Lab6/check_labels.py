"""Optional source audit. Use the published Train and Validation CSVs (see README)."""
import argparse, csv, hashlib
from pathlib import Path


def audit(folder):
    rows=[]
    for split in ('train','valid'):
        with (folder/('omg'+split.title()+'.csv')).open(encoding='utf-8-sig') as f:
            csv_rows=list(csv.DictReader(f))
            src={r['video']+'/'+r['utterance']:r for r in csv_rows}
        assert len(src)==len(csv_rows)
        with (Path('results')/(split+'.csv')).open(encoding='utf8') as f:
            for r in csv.DictReader(f):
                ref=src[r['clip']]
                err=max(abs(float(r['arousal'])-float(ref['arousal'])),abs(float(r['valence'])-float(ref['valence'])))
                assert err<1e-6
                rows.append(dict(split=split,clip=r['clip'],source=hashlib.sha256(ref['link'].encode()).hexdigest()[:24],
                                 max_error=err))
    tr={r['source'] for r in rows if r['split']=='train'}
    va=[r['source'] for r in rows if r['split']=='valid']
    print('Matched',len(rows),'max discrepancy',max(r['max_error'] for r in rows))
    print('Shared links',len(tr&set(va)),'validation clips on unseen links',sum(x not in tr for x in va))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    rows=audit(args.folder)
    if args.save:
        with args.save.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        with open('results/source_check.csv',encoding='utf8') as f:
            original=list(csv.DictReader(f))
        assert len(rows)==len(original)
        for r,s in zip(rows,original):
            assert all(str(v)==s[k] for k,v in r.items())
        print('Source table verified')

