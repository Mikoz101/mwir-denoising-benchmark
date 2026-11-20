import json,sys,os
F='decisions.json'
D=json.load(open(F)) if os.path.exists(F) else {}
def put(spec):
    for code,ids in spec.items():
        for i in ids: D[str(i)]=code
    json.dump(D,open(F,'w'),indent=0)
    print('decisions so far:',len(D))
