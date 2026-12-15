"""Create the Lakehouse monitor on the predictions table (first run) or refresh it."""

import argparse
import logging

from databricks.sdk import WorkspaceClient

from dab_project.ml.config import MLConfig
from dab_project.ml.monitoring import ensure_monitor_and_refresh

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("refresh_monitor")

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--env", required=True)
parser.add_argument("--catalog", default=None)
parser.add_argument("--assets_dir", required=True, help="Workspace folder for the monitor dashboard")
args = parser.parse_args()

cfg = MLConfig.from_yaml(args.config, args.env, args.catalog)
action = ensure_monitor_and_refresh(WorkspaceClient(), cfg, args.assets_dir)
logger.info("Monitor on %s %s", cfg.predictions_table_fqn, action)
