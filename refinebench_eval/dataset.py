"""
Dataset loading and management for RefineBench evaluation.
Loads data from Hugging Face datasets.
"""

import os
from typing import List, Dict, Any, Optional
from datasets import load_dataset
import logging

logger = logging.getLogger(__name__)


class RefineBenchDataset:
    """Handles loading and management of RefineBench dataset from Hugging Face"""
    
    # Domain mapping from full names to abbreviations
    DOMAIN_MAPPING = {
        'Law': 'law',
        'Humanities/Social Science': 'humanities',
        'Chemistry': 'chem',
        'Biology/Medicine': 'bio',
        'Physics': 'physics',
        'Other': 'other',
        'Economics/Business': 'economics',
        'Computer Science/AI': 'cs',
        'Statistics': 'statistics',
        'Engineering': 'engineering',
        'Math': 'math'
    }
    
    # Reverse mapping from abbreviations to full names
    DOMAIN_REVERSE_MAPPING = {v: k for k, v in DOMAIN_MAPPING.items()}
    
    def __init__(self, dataset_name: str = "RefineBench/RefineBench", cache_dir: Optional[str] = None):
        """
        Initialize RefineBench dataset loader.
        
        Args:
            dataset_name: Name of the dataset on Hugging Face
            cache_dir: Directory to cache the dataset
        """
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir
        self._dataset = None
        self._data_index_list = None
    
    def load_dataset(self) -> None:
        """Load the dataset from Hugging Face"""
        try:
            logger.info(f"Loading dataset: {self.dataset_name}")
            self._dataset = load_dataset(self.dataset_name, cache_dir=self.cache_dir)
            logger.info(f"Dataset loaded successfully. Size: {len(self._dataset['train'])}")
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    def get_data_index_list(self) -> List[str]:
        """Get list of data indices"""
        if self._dataset is None:
            self.load_dataset()
        
        if self._data_index_list is None:
            # Use actual index values from the dataset instead of range
            self._data_index_list = [instance['index'] for instance in self._dataset['train']]
        
        return self._data_index_list
    
    def get_instance(self, index: str) -> Dict[str, Any]:
        """Get a specific instance by index"""
        if self._dataset is None:
            self.load_dataset()
        
        try:
            # Find instance by actual index value instead of numeric position
            for i, instance in enumerate(self._dataset['train']):
                if instance['index'] == index:
                    instance_copy = instance.copy()
                    instance_copy['index'] = index  # Ensure index is preserved
                    return instance_copy
            
            # If not found, raise error
            raise IndexError(f"Index {index} not found in dataset")
            
        except Exception as e:
            logger.error(f"Invalid index {index}: {e}")
            raise
    
    def get_instances(self, indices: List[str]) -> List[Dict[str, Any]]:
        """Get multiple instances by indices"""
        return [self.get_instance(idx) for idx in indices]
    
    def filter_by_domain(self, domain: str) -> List[str]:
        """Filter data indices by domain (using abbreviation)
        
        Args:
            domain: Domain abbreviation (e.g., 'bio', 'cs', 'math')
        """
        if self._dataset is None:
            self.load_dataset()
        
        # Convert abbreviation to full name if needed
        full_domain = self.DOMAIN_REVERSE_MAPPING.get(domain, domain)
        
        filtered_indices = []
        for instance in self._dataset['train']:
            field = instance.get('field', '')
            if field == full_domain:
                filtered_indices.append(instance['index'])
        
        return filtered_indices
    
    def get_domain_list(self) -> List[str]:
        """Get list of available domain abbreviations"""
        if self._dataset is None:
            self.load_dataset()
        
        domains = set()
        for instance in self._dataset['train']:
            field = instance.get('field', '')
            if field in self.DOMAIN_MAPPING:
                domains.add(self.DOMAIN_MAPPING[field])
        
        return sorted(list(domains))
    
    def get_sample_instances(self, n: int = 5) -> List[Dict[str, Any]]:
        """Get a sample of instances for quick testing"""
        indices = self.get_data_index_list()[:n]
        return self.get_instances(indices)
    
    @classmethod
    def get_domain_abbreviation(cls, full_domain: str) -> str:
        """Convert full domain name to abbreviation"""
        return cls.DOMAIN_MAPPING.get(full_domain, full_domain)
    
    @classmethod
    def get_full_domain_name(cls, abbreviation: str) -> str:
        """Convert domain abbreviation to full name"""
        return cls.DOMAIN_REVERSE_MAPPING.get(abbreviation, abbreviation)
    
    @classmethod
    def get_all_domain_mappings(cls) -> Dict[str, str]:
        """Get all domain mappings (full name -> abbreviation)"""
        return cls.DOMAIN_MAPPING.copy()
    
    def __len__(self) -> int:
        """Get total number of instances"""
        if self._dataset is None:
            self.load_dataset()
        return len(self._dataset['train'])
    
    def __getitem__(self, index: str) -> Dict[str, Any]:
        """Get instance by index"""
        return self.get_instance(index)
