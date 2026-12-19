import json

import pytest

from credit_risk import train as train_module
from credit_risk.data import make_synthetic


@pytest.fixture(scope="session")
def applicants():
    return make_synthetic(n=3000)


@pytest.fixture(scope="session")
def trained(applicants, tmp_path_factory):
    # Log test runs to a throwaway database, not the real experiment history.
    train_module.MLFLOW_TRACKING_URI = f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/test.db"
    return train_module.train(applicants, source="synthetic-test")


@pytest.fixture(scope="session")
def model(trained):
    return trained[0]


@pytest.fixture(scope="session")
def report(trained):
    return trained[1]


@pytest.fixture(scope="session")
def model_dir(model, report, tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    model.save(path)
    (path / "report.json").write_text(json.dumps(report))
    return path
