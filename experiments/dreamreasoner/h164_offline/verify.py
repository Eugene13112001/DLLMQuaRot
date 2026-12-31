"""Offline consistency checks on the distributable archive."""
import csv, json, zipfile, hashlib, io
from collections import Counter
from pathlib import Path
from html.parser import HTMLParser

class Reader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cards={}
        self.block=None
        self.depth=0
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='details':
            self.depth+=1
            if attrs.get('class')=='case':
                self.current=attrs['id'][1:]
                assert self.current not in self.cards
                self.cards[self.current]=[]
        if tag=='pre':self.block=[]
    def handle_data(self,s):
        if self.block is not None:self.block.append(s)
    def handle_endtag(self,tag):
        if tag=='details':self.depth-=1
        if tag=='pre':
            self.cards[self.current].append(''.join(self.block))
            self.block=None

def check(archive):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        manifest=z.read('SHA256.txt').decode().splitlines()
        assert {x[66:] for x in manifest}==set(z.namelist())-{'SHA256.txt'}
        for x in manifest:assert hashlib.sha256(z.read(x[66:])).hexdigest()==x[:64]
        def table(name):
            return list(csv.DictReader(io.StringIO(z.read(name+'.csv').decode('utf-8-sig'),newline='')))
        pairs=table('pairs')
        html=Reader()
        html.feed(z.read('H164.html').decode())
        html.close()
        assert not html.depth and len(html.cards)==len(pairs)==77
        texts={}
        for p in pairs:
            names=[p['wrong'],p['correct']]
            assert p['pair']=='-'.join(names)
            card=html.cards[p['pair']]
            assert len(card)==2
            for n,s in zip(names,card):
                assert texts.setdefault(n,s)==s
        assert len(texts)==138
        for r in table('markers'):
            assert texts[r['text']][int(r['start']):int(r['end'])]==r['excerpt']
        events=table('events')
        assert len({r['id'] for r in events})==len(events)==157
        assert Counter(e['kind'] for e in events)=={'Pure':147,'Mixed':10}
        assert sum(e['no_follow']=='True' for e in events)==2
        assert Counter(p['kinds'] for p in pairs)=={'Pure':68,'Mixed':3,'Mixed+Pure':6}
        assert Counter(p['fate'] for p in pairs)==dict(rule=31,scope=17,value=18,guess=6,output=3,grading=1,unresolved=1)
        assert Counter(p['route'] for p in pairs)==dict(revision=4,trial=7,audit=1,other=59,fragile=5,grading=1)
        timing=table('timing')
        for p in pairs:
            if p['route']=='revision':
                for event in p['event_ids'].split():
                    by_tag={m['tag']:m for m in timing if m['id']==event}
                    for x,y in [('candidate','test'),('test','resolution')]:
                        assert int(by_tag[x]['end_step'])<int(by_tag[y]['start_step'])
        assert len(table('matched_tasks'))==9
        tests=table('substitutions')
        assert len(tests)==35 and {x['text'] for x in tests if x['matches']=='0'}=={'15','37','160'}
        assert len(json.loads(z.read('sources.json')))>8
        print('Verified',len(html.cards),'cards,',len(texts),'texts,',len(events),'events,',len(timing),'trace markers,',len(tests),'formula checks')
if __name__=='__main__':
    check(Path('out/h164_offline/H164_Offline.zip'))
