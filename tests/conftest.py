"""
Shared pytest fixtures for the Co^2L testing suite.
"""

import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import Mock, patch
import torch
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def mock_args():
    """Mock command-line arguments commonly used in the codebase."""
    args = Mock()
    args.batch_size = 32
    args.learning_rate = 0.1
    args.temp = 0.5
    args.epochs = 10
    args.model = 'resnet18'
    args.dataset = 'cifar10'
    args.data_folder = './datasets'
    args.mem_size = 200
    args.start_epoch = 0
    args.current_temp = 0.2
    args.past_temp = 0.01
    args.cosine = True
    args.syncBN = False
    args.warm = True
    args.trial = 0
    args.save_freq = 50
    args.print_freq = 10
    return args


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    return torch.randn(4, 3, 32, 32)


@pytest.fixture
def sample_labels():
    """Create sample labels tensor."""
    return torch.randint(0, 10, (4,))


@pytest.fixture
def mock_device():
    """Mock device configuration."""
    return torch.device('cpu')  # Always use CPU for tests


@pytest.fixture
def sample_features():
    """Create sample feature vectors for contrastive learning."""
    return torch.randn(8, 128)  # batch_size=8, feature_dim=128


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = Mock()
    model.eval = Mock()
    model.train = Mock()
    model.parameters = Mock(return_value=[torch.randn(10, requires_grad=True)])
    model.forward = Mock(return_value=torch.randn(4, 10))
    return model


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer."""
    optimizer = Mock()
    optimizer.zero_grad = Mock()
    optimizer.step = Mock()
    optimizer.param_groups = [{'lr': 0.1}]
    return optimizer


@pytest.fixture
def sample_dataset_config():
    """Sample dataset configuration for testing."""
    return {
        'name': 'cifar10',
        'num_classes': 10,
        'image_size': 32,
        'mean': [0.4914, 0.4822, 0.4465],
        'std': [0.2023, 0.1994, 0.2010]
    }


@pytest.fixture
def mock_dataloader():
    """Create a mock DataLoader."""
    dataloader = Mock()
    # Create sample batch data
    batch_data = [
        (torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,)))
    ]
    dataloader.__iter__ = Mock(return_value=iter(batch_data))
    dataloader.__len__ = Mock(return_value=1)
    return dataloader


@pytest.fixture
def mock_logger():
    """Create a mock logger for tensorboard."""
    logger = Mock()
    logger.log_value = Mock()
    return logger


@pytest.fixture
def test_checkpoint_dir(temp_dir):
    """Create a test directory for model checkpoints."""
    checkpoint_dir = os.path.join(temp_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    return checkpoint_dir


@pytest.fixture
def sample_loss_values():
    """Create sample loss values for testing."""
    return {
        'contrastive_loss': 2.5,
        'classification_loss': 1.8,
        'total_loss': 4.3
    }


@pytest.fixture
def mock_transforms():
    """Create mock data transforms."""
    transform = Mock()
    transform.__call__ = Mock(return_value=torch.randn(3, 32, 32))
    return transform


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def mock_cuda():
    """Mock CUDA availability for testing."""
    with patch('torch.cuda.is_available', return_value=False):
        with patch('torch.cuda.device_count', return_value=0):
            yield


@pytest.fixture
def sample_memory_buffer():
    """Create a sample memory buffer for continual learning tests."""
    buffer_size = 100
    feature_dim = 128
    return {
        'features': torch.randn(buffer_size, feature_dim),
        'labels': torch.randint(0, 10, (buffer_size,)),
        'size': buffer_size
    }