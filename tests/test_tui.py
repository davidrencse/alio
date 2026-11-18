import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from alio.tui import ScreenState, display_text, local_models, model_config


