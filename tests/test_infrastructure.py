"""
Validation tests to verify the testing infrastructure is working correctly.
"""

import pytest
import torch
import numpy as np
import os
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestInfrastructure:
    """Test class to validate testing infrastructure setup."""
    
    def test_pytest_is_working(self):
        """Basic test to ensure pytest is functioning."""
        assert True
    
    def test_torch_import(self):
        """Verify PyTorch is available and working."""
        assert torch.__version__ is not None
        tensor = torch.randn(2, 3)
        assert tensor.shape == (2, 3)
    
    def test_numpy_import(self):
        """Verify NumPy is available and working."""
        array = np.array([1, 2, 3])
        assert array.sum() == 6
    
    def test_fixtures_available(self, temp_dir, sample_tensor, mock_args):
        """Test that shared fixtures from conftest.py are working."""
        # Test temp_dir fixture
        assert os.path.exists(temp_dir)
        assert os.path.isdir(temp_dir)
        
        # Test sample_tensor fixture
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (4, 3, 32, 32)
        
        # Test mock_args fixture
        assert hasattr(mock_args, 'batch_size')
        assert mock_args.batch_size == 32
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit test marker is working."""
        assert True
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration test marker is working."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow test marker is working."""
        assert True
    
    def test_mock_functionality(self, mock_model, mock_optimizer):
        """Test that mocking functionality is available."""
        # Test mock model
        assert mock_model is not None
        assert hasattr(mock_model, 'eval')
        assert hasattr(mock_model, 'train')
        
        # Test mock optimizer
        assert mock_optimizer is not None
        assert hasattr(mock_optimizer, 'zero_grad')
        assert hasattr(mock_optimizer, 'step')
    
    def test_random_seeds_set(self):
        """Test that random seeds are properly set for reproducibility."""
        # Test torch random seed
        torch.manual_seed(42)
        tensor1 = torch.randn(3, 3)
        torch.manual_seed(42)
        tensor2 = torch.randn(3, 3)
        assert torch.allclose(tensor1, tensor2)
        
        # Test numpy random seed
        np.random.seed(42)
        array1 = np.random.randn(3, 3)
        np.random.seed(42)
        array2 = np.random.randn(3, 3)
        assert np.allclose(array1, array2)
    
    def test_project_structure_accessible(self):
        """Test that project modules can be imported."""
        # Test that we can access project root
        project_root = Path(__file__).parent.parent
        assert project_root.exists()
        
        # Test that main modules exist
        main_py = project_root / "main.py"
        util_py = project_root / "util.py"
        datasets_py = project_root / "datasets.py"
        
        assert main_py.exists()
        assert util_py.exists()  
        assert datasets_py.exists()
        
        # Test networks directory
        networks_dir = project_root / "networks"
        assert networks_dir.exists()
        assert (networks_dir / "mlp.py").exists()
        assert (networks_dir / "resnet_big.py").exists()


def test_basic_functionality():
    """Simple standalone test function."""
    assert 1 + 1 == 2


def test_environment_setup():
    """Test that the test environment is properly configured."""
    # Test that we're in the correct directory structure
    current_file = Path(__file__)
    assert current_file.name == "test_infrastructure.py"
    assert current_file.parent.name == "tests"
    
    # Test that pytest configuration is loaded
    # This would be indicated by the proper test discovery
    assert True