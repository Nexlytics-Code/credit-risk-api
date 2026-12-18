import pytest

from credit_risk import train as train_module
from credit_risk.data import make_synthetic


@pytest.fixture(scope="session")
def applicants():
    return make_synthetic(n=3000)


@pytest.fixture(scope="session")
def model(applicants, tmp_path_factory):
    # Log test runs to a throwaway database, not the real experiment history.
    train_module.MLFLOW_TRACKING_URI = f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/test.db"
    return train_module.train(applicants, source="synthetic-test")


@pytest.fixture(scope="session")
def model_dir(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    model.save(path)
    return path
