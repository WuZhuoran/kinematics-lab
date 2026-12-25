from datetime import date

import pytest

from kinematics_lab.storage.consent import ConsentError, register_path, require_consent
from tests.support.sessions import write_register

TODAY = date(2027, 2, 20)
RECORDING = frozenset({"recording"})


def test_registered_adult_consent_allows_recording_and_sets_the_retention_date(tmp_path):
    write_register(tmp_path, retention_until="2028-02-20")

    registered = require_consent(tmp_path, "C-0007", RECORDING, TODAY)

    assert registered.consent.consent_id == "C-0007"
    assert registered.consent.uses == ("analysis", "recording")
    assert registered.retention_until == date(2028, 2, 20)


def test_recording_is_refused_without_a_register(tmp_path):
    with pytest.raises(ConsentError, match="cannot read the consent register"):
        require_consent(tmp_path, "C-0007", RECORDING, TODAY)


def test_recording_is_refused_for_an_unknown_consent_id(tmp_path):
    write_register(tmp_path)

    with pytest.raises(ConsentError, match="found 0 rows for consent 'C-9999'"):
        require_consent(tmp_path, "C-9999", RECORDING, TODAY)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"uses": "analysis"}, "does not cover recording"),
        ({"uses": "recording filming"}, "unknown uses"),
        ({"withdrawn_on": "2027-01-05"}, "was withdrawn on 2027-01-05"),
        ({"retention_until": "2027-02-19"}, "has passed"),
        ({"retention_until": ""}, "retention_until"),
        ({"subject_is_minor": ""}, "must be yes or no"),
        ({"subject_is_minor": "yes"}, "for a minor and needs"),
        ({"subject_is_minor": "yes", "guardian_consent_id": "G-1"}, "for a minor and needs"),
        ({"subject_is_minor": "yes", "school_consent_id": "S-1"}, "for a minor and needs"),
    ],
)
def test_recording_is_refused_with_the_reason_when_consent_is_not_valid(tmp_path, changes, message):
    write_register(tmp_path, **changes)

    with pytest.raises(ConsentError, match=message):
        require_consent(tmp_path, "C-0007", RECORDING, TODAY)


def test_a_minor_can_be_recorded_with_guardian_and_school_consent(tmp_path):
    write_register(
        tmp_path, subject_is_minor="yes", guardian_consent_id="G-1", school_consent_id="S-1"
    )

    consent = require_consent(tmp_path, "C-0007", RECORDING, TODAY).consent

    assert consent.subject_is_minor
    assert (consent.guardian_consent_id, consent.school_consent_id) == ("G-1", "S-1")


def test_a_register_with_other_columns_is_rejected(tmp_path):
    path = register_path(tmp_path)
    path.parent.mkdir()
    path.write_text("consent_id,name\nC-0007,Somebody\n")

    with pytest.raises(ConsentError, match="the header must be"):
        require_consent(tmp_path, "C-0007", RECORDING, TODAY)
