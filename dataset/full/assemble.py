"""Build the four-field release from public training splits and the local Dolly pilot."""
import ast
import argparse
import hashlib
import json
import operator
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--inputs',type=Path,required=True,help='Folder containing the two public training downloads')
parser.add_argument('--project',type=Path,required=True,help='ShakeLLMpeare repository containing the roadmap and pilot')
parser.add_argument('--out',type=Path,required=True,help='New folder for the rebuilt JSONL files')
args=parser.parse_args()
base,project,folder=args.inputs,args.project,args.out
rng = random.Random(42)
fields = ('instruction','original_output','output','category')
rows, groups, pins, origins, traces = [], [], {}, [], []
seen = set()
blocked = Counter()
def norm(s):
    return ' '.join(re.findall(r'\w+',s.casefold()))
def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
road = (project/'ShakeLLMpeare_Roadmap.md').read_text(encoding='utf8')
section = road.split('**A. General knowledge**',1)[1].split('Keep this benchmark',1)[0]
section = re.sub(r'\*\*[B-H]\..*?\*\*','',section,flags=re.S)
benchmark = [norm(q) for q in re.split(r'(?:^|\s)\d+\.\s+',section) if q.strip()]
assert len(benchmark)==32
bench_sets=[set(q.split()) for q in benchmark]
def eligible(q,text):
    k=norm(q)
    if k in seen or any(len(set(k.split()) & b)/len(set(k.split()) | b)>.48 for b in bench_sets):
        return False
    return not re.search(r'\b(?:bombs?|explosives?|weapons?|rifles?|missiles?|guns?|kill|shoot|ammunition|assault|pathogens?|virus|viruses|toxin|poison|suicide|malware|exploit|phishing|terrorist|attack|nuclear|firearms?)\b',text,re.I)
def add(q,modern,out,cat,group,origin,ref,short=None):
    k=norm(short or q)
    assert k not in seen and all(isinstance(s,str) and s.strip() for s in (q,modern,out,cat))
    seen.add(k)
    rows.append(dict(zip(fields,(q,modern,out,cat))))
    groups.append(group)
    origins.append(origin)
    traces.append(ref)

# Inspectable fixes to the pilot. Keep the raw modern answer unchanged.
fixes={
    'What event triggered the start of WWI?':"The assassination of Archduke Franz Ferdinand did set the July Crisis in motion, and war followed.",
    'Which is the albino direwolf in Game of Thrones?':"Ghost is the albino whelp whom Jon Snow taketh for his own.",
    'Which movie features the original song, "City of Stars"?':"Thou wilt hear it in La La Land, the 2016 film in which Seb is a jazz pianist and Mia an aspiring actress.",
    'What are three cities on the west coast of Florida?':"Upon Florida’s western shore lie Naples, Tampa, and Sarasota.",
    'What is React?':"React is a JavaScript library wherewith developers build user interfaces.",
    'Provide a list of body parts that are only three letters long. Here are some body parts that are three lettered words: toe, rib, eye, ear, leg and jaw.':"Count them thus: toe, rib, eye, ear, leg, and jaw.",
    "What's the best way to study for a test?":"First learn what matter the test shall cover, and see that thou understandest it. Spread thy study over several days, lest all thy labour fall upon the final night.",
    'How many teaspoons are in a tablespoon?':"In US measure, three teaspoons make one tablespoon.",
}
for name in ('train','validation','test'):
    for i,r in enumerate(lines(project/'dataset'/'pilot'/(name+'.jsonl'))):
        q=r['instruction']
        group='pilot:'+name
        pins[group]=name
        add(q,r['original_output'],fixes.get(q,r['output']),r['category'],group,'Dolly',f'{name}:{i}')

# The only expressions accepted from public data are numeric arithmetic trees.
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def value(node):
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):
        return Fraction(str(node.value))
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub): return -value(node.operand)
    if isinstance(node,ast.BinOp) and type(node.op) in ops: return ops[type(node.op)](value(node.left),value(node.right))
    raise ValueError('unsupported arithmetic')
tag=re.compile(r'<<([^<>=]+)=([-\d,.]+)>>')
number=re.compile(r'\d+(?:[.,]\d+)*')
gsm=lines(base/'gsm-train.jsonl')
order=list(range(len(gsm)))
rng.shuffle(order)
inflections={'has':'hath','needs':'needeth','spends':'spendeth','earns':'earneth','gets':'getteth','takes':'taketh','costs':'costeth','sells':'selleth','buys':'buyeth','wants':'desireth','gives':'giveth','receives':'receiveth','keeps':'keepeth','uses':'useth','makes':'maketh','owes':'oweth','contains':'containeth','equals':'equalleth'}
endings=["Thus thy reckoning yieldeth {}.","The answer thou seekest is {}.","Gather the reckoning together, and thou hast {}.","So doth the account come to {}.","By this reckoning, the answer is {}.","Hence thou mayst set down {}."]
for idx in order:
    if origins.count('GSM8K')>=2100: break
    q=gsm[idx]['question'].strip()
    sol=gsm[idx]['answer']
    work,sep,last=sol.rpartition('#### ')
    matches=list(tag.finditer(work))
    if not sep or not 2<=len(matches)<=8 or len(matches)!=work.count('<<') or not eligible(q,q+sol): continue
    try:
        for m in matches:
            calc=value(ast.parse(m[1].replace(',',''),mode='eval').body)
            assert calc==Fraction(m[2].replace(',',''))
            printed=re.match(r'-?[\d,]+(?:\.\d+)?',work[m.end():])
            assert printed and calc==Fraction(printed[0].rstrip(',').replace(',',''))
        assert calc==Fraction(last.strip().replace(',',''))
    except (ValueError,AssertionError,SyntaxError,ZeroDivisionError): 
        blocked['math annotation failed exact recalculation']+=1
        continue
    plain=tag.sub('',work).strip()
    # Apply inflections only to an explicit singular subject, avoiding plural nouns like "costs".
    stem=re.compile(r'\b(he|she|it) ('+'|'.join(inflections)+r')\b',re.I)
    styled=stem.sub(lambda m:m[1]+' '+inflections[m[2].lower()],plain)
    styled=re.sub(r'\b[Tt]his means that\b','It followeth that',styled)
    styled=re.sub(r'(?m)^So,? ','Thus ',styled)
    out=styled+'\n'+endings[idx%len(endings)].format(last.strip())
    assert number.findall(out)==number.findall(plain+' '+last)
    add(q,sol,out,'worked_math','math:'+re.sub(r'\d+','#',norm(q)),'GSM8K',str(idx))
assert origins.count('GSM8K')==2100

# These questions use actual Python behavior and a second, explicit calculation.
words='amber apple ash birch brook cedar cloud coral dawn dusk elm fern flint frost grove hazel hill ivy jade lake lark leaf maple mint moss oak olive pearl pine plum pond quartz reed rose sage silk snow star stone sun tide vale vine willow wind wren'.split()
for i in range(450):
    a,b,c=rng.sample(words,3)
    family=i%6
    if family==0:
        expr=f'{(a+"-"+b+"-"+c)!r}.split("-")[1]'; actual=(a+'-'+b+'-'+c).split('-')[1]; expected=b
        why='The split maketh three parts, and index 1 chooseth the second.'
    elif family==1:
        expr=f'{(a,b,c)!r}[-2]'; actual=(a,b,c)[-2]; expected=b
        why='Count back two places from the end, and thou findest the middle entry.'
    elif family==2:
        # Make the input unique across the full family.
        expr=f'{(a+b)!r}[::-1]'; actual=(a+b)[::-1]; expected=''.join(reversed(a+b))
        why='The step of minus one readeth the whole string backwards.'
    elif family==3:
        expr=f'len(set({[a,b,a,c,b]!r}))'; actual=len(set([a,b,a,c,b])); expected=3
        why='Each distinct word is counted once, though some appear twice.'
    elif family==4:
        expr=f'{(a,c,b)!r}[1:]'; actual=(a,c,b)[1:]; expected=(c,b)
        why='The slice beginneth at index 1 and taketh all that followeth.'
    else:
        expr=f'{dict(zip((a,b,c),(2,5,8)))!r}.get({b!r})'; actual=dict(zip((a,b,c),(2,5,8))).get(b); expected=5
        why='The named key hath this value in the dictionary.'
    assert actual==expected
    q=f'What value does this Python expression return? Explain briefly.\n\n{expr}'
    if not eligible(q,q): continue
    literal=repr(actual)
    modern_why=['Splitting on hyphens gives three pieces. Index 1 selects the second.','Index -2 selects the second item from the end.','A step of -1 reverses the string.','A set keeps one copy of each distinct word.','The slice takes all items starting at index 1.','The lookup returns the value stored under this key.'][family]
    add(q,f'{literal}. {modern_why}',f'It returneth `{literal}`. {why}','python','code:'+str(family),'project-authored',expr)

squad=json.loads((base/'squad-train.json').read_text(encoding='utf8'))['data']
pool=[(article['title'],p) for article in squad for p in article['paragraphs']]
rng.shuffle(pool)
for title,p in pool:
    if len(rows)>=5000: break
    passage=p['context']
    if not 150<=len(passage)<=1500: continue
    for qa in sorted(p['qas'],key=lambda x:hashlib.sha256(x['id'].encode()).hexdigest()):
        short=qa['question'].strip()
        ans=qa['answers'][0]; answer=ans['text'].strip(); pos=ans['answer_start']
        if not answer or len(answer)>95 or not eligible(short,passage+' '+short) or '\n' in answer: continue
        if passage[pos:pos+len(answer)]!=answer: continue
        bounds=list(re.finditer(r'(?:^|(?<=[.!?])\s+)(\S.*?(?:[.!?](?=\s|$)|$))',passage,re.S))
        evidence=next((m[1] for m in bounds if m.start(1)<=pos and pos+len(answer)<=m.end(1)),None)
        if not evidence or len(evidence)>350 or len(evidence)<30 or evidence==answer: continue
        q=f'{short}\nGive the answer and quote the sentence that supports it.\n\n{passage}'
        label=['Mark these words','The passage beareth witness','Here stand the words themselves','The account telleth it thus','Read thou this sentence','The proof lieth in these words','Hear how the passage putteth it','Thou mayst read'][int(qa['id'][-4:],16)%8]
        modern=f'{answer}\nSupporting sentence: “{evidence}”'
        answers={
            'who':('The name thou seekest is {}.','The account nameth {}.'),
            'where':('The place thou seekest is {}.','The passage giveth the place as {}.'),
            'when':('The time is given as {}.','Mark the time here given: {}.'),
            'how many':('By the count here given, the answer is {}.','The tally thou seekest is {}.'),
            'how much':('The amount here given is {}.','Thou wilt find the quantity given as {}.'),
        }
        kind=next((p for p in answers if short.lower().startswith(p+' ')),None)
        voice=answers.get(kind,('Thou wilt find the answer here: {}.','The answer, as the passage hath it, is {}.'))
        direct=voice[int(qa['id'][-3:],16)%2].format(answer)
        out=f'{direct}\n{label}: “{evidence}”'
        assert answer in out.splitlines()[0] and out.endswith('“'+evidence+'”') and evidence in passage
        add(q,modern,out,'reading_comprehension','article:'+title,'SQuAD',qa['id'],short)
        break
assert len(rows)==5000
members=defaultdict(list)
for i,g in enumerate(groups): members[g].append(i)
parts={k:[] for k in ('train','validation','test')}
targets=dict(train=4000,validation=500,test=500)
for g,k in pins.items(): parts[k].extend(members[g])
# Allocate each source proportionally, placing whole groups together.
for origin in ['project-authored','SQuAD','GSM8K']:
    subsets=[v for g,v in members.items() if g not in pins and origins[v[0]]==origin]
    rng.shuffle(subsets)
    cumulative=sum(map(len,parts.values()))+sum(map(len,subsets))
    interim={'validation':round(cumulative*.1),'test':round(cumulative*.1)}
    interim['train']=cumulative-2*interim['test']
    for batch in sorted(subsets,key=len,reverse=True):
        k=max(parts,key=lambda k:(interim[k]-len(parts[k]))/targets[k])
        parts[k].extend(batch)
assert all(len(parts[k])==v for k,v in targets.items())
assert len(set(norm(r['instruction']) for r in rows))==5000
assert max(len({k for k,ids in parts.items() if set(ids).intersection(v)}) for v in members.values())==1
folder.mkdir(exist_ok=False)
def save(name,data):
    with (folder/name).open('x',encoding='utf8',newline='\n') as f:
        for r in data: f.write(json.dumps(r,ensure_ascii=False).replace('\u2028','\\u2028').replace('\u2029','\\u2029').replace('\u0085','\\u0085')+'\n')
save('all.jsonl',rows)
for k,ids in parts.items():
    rng.shuffle(ids); save(k+'.jsonl',[rows[i] for i in ids])
assert sorted([json.dumps(r) for k in parts for r in lines(folder/(k+'.jsonl'))])==sorted(json.dumps(r) for r in lines(folder/'all.jsonl'))
assert all(tuple(r)==fields and all(r.values()) for r in lines(folder/'all.jsonl'))
save('source-index.jsonl',[dict(line=i+1,source=s,record=t) for i,(s,t) in enumerate(zip(origins,traces))])
report=dict(rows=len(rows),sources=Counter(origins),categories=Counter(r['category'] for r in rows),splits={k:dict(total=len(v),sources=Counter(origins[i] for i in v)) for k,v in parts.items()},screening_counts=blocked,pilot_edits=len(fixes),input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'gsm-train.jsonl',base/'squad-train.json']})
(folder/'checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(report)
