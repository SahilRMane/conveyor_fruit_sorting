"""Test-only delivery interruption on the physical pickup subscriber."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'M5F-seeded-selector'))
import run_episode
from ownership_core import require, ns


class InterruptedPickup(run_episode.InspectedSortController):
    held = None
    injection = None

    def receive_belief(self, message):
        if (self.active and self.input_enabled and self.phase=='moving_pregrasp'
                and self.recovery and not self.recovery.events and self.pickup_begin_ns
                and self.now_ns()-self.pickup_begin_ns > 500_000_000 and self.belief
                and len(message.targets)==1):
            b = message.targets[0]
            if (b.valid and b.camera_only and b.track_id==self.belief.track_id and
                    message.episode_id==self.epoch.episode_id and b.view_id==self.belief.view_id
                    and ns(b.header.stamp)>ns(self.belief.header.stamp)):
                if self.injection is None:
                    self.injection = dict(epoch=self.input_epoch,track=int(b.track_id),
                                          retained_ns=ns(self.belief.header.stamp),withheld=[],zeros=[])
                    self.result['delivery_interruption'] = self.injection
                self.injection['withheld'].append(ns(b.header.stamp))
                self.held = message
                return
        self.held = None
        super().receive_belief(message)

    def send(self):
        super().send()
        if self.injection and self.recovery.pending and self.input_enabled:
            row = self.last_tracking
            require(self.input_epoch == self.injection['epoch'] and self.owner['owner']=='SERVO',
                    'Brake lost ownership')
            require(not any(row['linear_m_s']+row['angular_rad_s']), 'Nonzero brake')
            self.injection['zeros'].append(row['time_ns'])
            if self.held:
                super().receive_belief(self.held)
                self.held = None


def verify(report):
    controller = report['controller']
    evidence = controller['interception']
    fault = controller['delivery_interruption']
    event, = evidence['recoveries']
    age = event['start_ns']-event['capture_ns']
    fresh = event['start_ns']+event['elapsed_ns']-event['resume_capture_ns']
    require(evidence['mode']=='recovery' and event['status']=='RESUMED'
            and fault['withheld'] and fault['retained_ns']==event['capture_ns']
            and len(fault['zeros'])==evidence['brakes']>0
            and 90_000_000<=age<150_000_000 and 0<=fresh<60_000_000
            and event['resume_capture_ns']>event['capture_ns']
            and 0<min(event['elapsed_ns'],event['elapsed_wall_ns'])
            and max(event['elapsed_ns'],event['elapsed_wall_ns'])<160_000_000,
            'Invalid brake or resumption evidence')
    require(report['physical_grasp']==report['placement_status']==report['inbound']['status']=='PASS'
            and report['timing']['status']==report['wrist_timing']['status']=='PASS',
            'Missing physical proof')
    return dict(status='PASS',fixture=report['fixture'],event=event,interruption=fault,
                age_ms=age/1e6,resume_age_ms=fresh/1e6,selected_bin=report['physical']['selected_bin'],
                inbound=report['inbound'],final_owner=report['final_owner'],reset=report['final_reset_status'],
                overlaps=report['overlap_violations'])


if __name__ == '__main__':
    # Isolated test process. All other components, including the evaluator,
    # use the original subscriptions and the unmodified production controller.
    with patch.object(run_episode,'InspectedSortController',InterruptedPickup):
        raise SystemExit(run_episode.main())
