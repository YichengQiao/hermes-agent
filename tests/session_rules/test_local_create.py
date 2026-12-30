"""A damaged frozen create request never identifies a retry (#179360)."""

import pytest

from persistence.core.errors import AuthorityRefusal
from session_rules.local_create import refused_retry_detail, same_create_request, same_create_retry


@pytest.mark.parametrize('broken', [
    '{bad', 'null', '[]', '"not an object"', '1', None,
    '{"model_requested":"m","route_derived":1}',
    '{"model_requested":"m","route_derived":[["provider"]]}',
])
def test_an_unreadable_request_never_matches_or_reports_changed_fields(broken):
    request = '{"text":"hi","route":"r"}'
    assert same_create_request(request, request)
    assert not same_create_request(broken, request)
    assert not same_create_request(request, broken)
    assert not same_create_request(broken, broken)
    saved = {'request_json': broken}
    assert not same_create_retry(saved, request, {})
    with pytest.raises(AuthorityRefusal) as refused:
        refused_retry_detail(saved, request, {})
    assert (refused.value.reason, refused.value.field) == ('storage_unavailable', 'request_json')
    assert 'changed:' not in refused.value.detail
