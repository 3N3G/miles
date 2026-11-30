"""Keep calendar repairs inside the original sampled-evaluation GPU budget."""

import datetime
import json
from pathlib import Path

COUNTDOWN_SAMPLED_AUTHORIZATIONS = (
    'countdown_sampled_20261130.authorization.json',
    'countdown_sampled_queue_extension_20261130.authorization.json',
)


def budget_authorizations(filename):
    """Both calendars charge the same pool, including failed and canceled jobs."""
    if filename in COUNTDOWN_SAMPLED_AUTHORIZATIONS:
        return frozenset(COUNTDOWN_SAMPLED_AUTHORIZATIONS)
    return frozenset((filename,))


def load_authorization(directory, filename):
    if Path(filename).name != filename:
        raise ValueError('Authorization must name one repository file')
    value = json.loads((directory/filename).read_text())
    if filename == COUNTDOWN_SAMPLED_AUTHORIZATIONS[1]:
        original = json.loads((directory/COUNTDOWN_SAMPLED_AUTHORIZATIONS[0]).read_text())
        shared = ('agent_session_uuid', 'started_at_utc', 'maximum_simultaneous_gpus',
                  'maximum_allocated_gpu_seconds', 'maximum_reserved_gpu_seconds',
                  'prior_exploration_gpu_hours', 'combined_gpu_hour_ceiling')
        if (value.get('shared_gpu_budget_authorization') != COUNTDOWN_SAMPLED_AUTHORIZATIONS[0]
                or any(value.get(key) != original[key] for key in shared)):
            raise ValueError('A queue calendar repair cannot reset or enlarge the GPU budget')
        difference = (datetime.datetime.fromisoformat(value['deadline_utc'])
                      - datetime.datetime.fromisoformat(original['deadline_utc']))
        if not datetime.timedelta() < difference <= datetime.timedelta(hours=12):
            raise ValueError('The queue repair permits at most twelve extra calendar hours')
    return value
