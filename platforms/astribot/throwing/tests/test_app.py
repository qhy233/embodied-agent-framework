import asyncio
import pytest
from src.main import health,validate,actions,dispatch,logic
from fastapi import HTTPException


def test_health_and_readonly_validation():
    assert asyncio.run(health())['status']=='ok'
    assert asyncio.run(validate())['passed']
    assert logic._throw.worker is None


def test_business_action_inventory_and_invalid_request():
    assert {a['name'] for a in asyncio.run(actions())['actions']}=={'ping','enter_throw_mode','controller_input','arrow_status','stop_throw','check_simulation','prepare_simulation'}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(dispatch('enter_throw_mode',{'arrow_present':False,'confirmed':True}))
    assert exc.value.status_code==400
