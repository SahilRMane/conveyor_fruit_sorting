"""Negative control. Withhold valid pregrasp target updates until the route expires."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from recovery import InterruptedPickup, run_episode
from ownership_core import ns


class Outage(InterruptedPickup):
    evidence = None

    def receive_belief(self, message):
        if self.injection and self.input_enabled and self.phase=='moving_pregrasp':
            if len(message.targets)==1:
                b = message.targets[0]
                if (b.valid and b.camera_only and b.track_id==self.belief.track_id
                        and message.episode_id==self.epoch.episode_id and b.view_id==self.belief.view_id):
                    self.injection['withheld'].append(ns(b.header.stamp))
                    return
        super().receive_belief(message)
        if self.injection:
            self.held = None
            Outage.evidence = self.injection


if __name__ == '__main__':
    out = Path(sys.argv[sys.argv.index('--output-dir')+1])
    try:
        with patch.object(run_episode,'InspectedSortController',Outage):
            raise SystemExit(run_episode.main())
    finally:
        if Outage.evidence:
            (out/'outage.json').write_text(json.dumps(Outage.evidence,indent=2))
