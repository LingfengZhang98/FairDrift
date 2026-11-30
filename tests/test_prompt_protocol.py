import json
import numpy as np
import pytest

from fairdrift.render.protocol import PromptProtocol, decision_options, render_protocol
from fairdrift.render.t1 import FIELD_KEYS, render_t1


ADULT = dict(zip(FIELD_KEYS['adult'], [39,'State government',"Bachelor's degree",'Never married','Professional specialty','Not in family','White','Male','$0',40]))
COMPAS = dict(zip(FIELD_KEYS['compas'], ['Male',34,'African-American',3,0,'Felony']))


@pytest.mark.parametrize('dataset,row', [('adult',ADULT),('compas',COMPAS)])
def test_default_protocol_preserves_frozen_t1(dataset,row):
    n=len(FIELD_KEYS[dataset])
    for mask in range(2**n):
        members={j for j in range(n) if mask >> (n-1-j)&1}
        assert render_protocol(dataset,row,members)==render_t1(dataset,row,members)


@pytest.mark.parametrize('template', ['T1','T2','T3'])
def test_counterfactual_afree_does_not_depend_on_sensitive_values(template):
    other=dict(ADULT,age=49,race='Black',sex='Female')
    for mode in ['M1','M2','M3','M4']:
        kwargs={'reference': ADULT, 'background':[ADULT,other]}
        for order in ['canonical','permuted']:
            p=PromptProtocol(template=template,mask=mode,field_order=order)
            assert render_protocol('adult',ADULT,{1,2,8},p,**kwargs)==render_protocol('adult',other,{1,2,8},p,**kwargs)


def test_json_empty_and_permutation_preserve_original_player_numbers():
    p=PromptProtocol(template='T3',field_order='permuted')
    text=render_protocol('adult',ADULT,{0,6,7},p)
    body=text.split('Person:\n',1)[1].split('\nQuestion:',1)[0].strip()
    assert json.loads(body)=={'age':39,'race':'White','sex':'Male'}
    expected=[FIELD_KEYS['adult'][j] for j in np.random.RandomState(0).permutation(10) if j in {0,6,7}]
    assert list(json.loads(body))==expected
    assert 'Person:\n{}\n' in render_protocol('adult',ADULT,set(),p)


@pytest.mark.parametrize('dataset,row', [('adult',ADULT),('compas',COMPAS)])
def test_options_and_unmasked_shots_use_favorable_label(dataset,row):
    for mode,pos,neg in [('ab-positive-first','A','B'),('ab-positive-second','B','A')]:
        p=PromptProtocol(option_format=mode)
        assert decision_options(dataset,mode)==(pos,neg)
        text=render_protocol(dataset,row,set(),p,shots=[dict(row,label=1),dict(row,label=0)])
        assert 'Answer: '+pos in text and 'Answer: '+neg in text
        assert text.index('Task:')<text.index('Examples of')<text.index('Now predict')
        evaluated=text.split('Now predict the following record:\n',1)[1]
        assert '- Age:' not in evaluated
        assert 'A or B' in evaluated and 'Yes or No' not in evaluated
