"""One physical ROS sort with a camera-bound nine-label condition route."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from produce import TOOLS, WristModel, digest
sys.path[:0] = [str(TOOLS/name) for name in ('M5F-seeded-selector','M5B-moving-views')]
from run_episode import (inspection_targets, graph_ready, reset_reference, config, moving_config,
                         IntegratedExecutor, InspectedSortController, IntegratedEvaluator,
                         FullCollectionWindow, wrist_timing_report, runtime_configuration,
                         planning_configuration, require, write_json)
from run_m5e import (capture, pick_reserve, proposal_from_capture, check_handoff,
                     RouteLease, forecast, remaining)
from probe_m5b import Inspector
from inbound import configure, verify_inbound
from produce_config import configure_produce
from batch_core import pass_runout_s, verify_pass


class ProduceController(InspectedSortController):
    def pickup(self, folder):
        # C is farther from the retract pose. Limit loaded dwell by reducing
        # handoffs, retaining full MoveIt path, tilt, slip and speed checks.
        if self.current_route()['bin_id']=='bin_c':
            self.s['transfer_segment_m'] = .065
        return super().pickup(folder)

    def classifier_directory(self):
        return self.inspector.model.path.parent


def inspect(control, out, limits):
    mc = control.mc
    control.prime_timing()
    control.start_transport()
    start = control.now()
    control.wait_sim(2.)
    control.until(lambda: control.target()['predicted_x_m']<=mc['assess_trigger_x_m'],
                  timeout=mc['entry_wait_wall_s'],sim_timeout=mc['entry_wait_sim_s'])
    control.begin_operation('initial_assess',capture=True)
    evidence = capture(control,'assess',out)
    horizon = control.target()['remaining_s']
    reserve = pick_reserve(mc)
    control.operation = None
    scores = evidence['class_evidence']['probabilities']
    if max(scores)<mc['acceptance_confidence'] or horizon<=reserve:
        return dict(samples=[evidence],transport_start_ns=start,decision=dict(action='PASS',
                    reason='uncertain_or_late',probabilities=scores,evidence_capture_ns=evidence['capture_ns']))
    now = control.now()
    decision = proposal_from_capture(evidence,'assess',control,now,horizon,reserve)
    decision['reason'] = 'wrist_rgb_produce'
    target = next(b for b in control.history
                  if b['capture_ns']==evidence['track_binding']['overhead_capture_ns'])
    wrist = dict(episode_id=evidence['episode_id'],capture_ns=evidence['capture_ns'],frame_id='world',
                 view_id='wrist',valid=True,position=evidence['handle_xyz'])
    feedback = dict(fresh=control.feedback_snapshot()['fresh'],
                    fingers_open=all(control.q[n]>=.039 for n in ('panda_finger_joint1','panda_finger_joint2')))
    handoff = check_handoff(decision,target,wrist,control.owner,feedback,now_ns=now,
        episode=control.episode,config=mc,filter_config=control.filter_config,
        model_sha=control.model.sha,forecast=forecast,remaining=remaining)
    control.route_lease = RouteLease(decision,control.model.sha,limits['maximum_route_age_sim_s'])
    control.route_lease.check(control.overhead,control.now(),mc)
    control.publish_decision(decision)
    return dict(samples=[evidence],decision=decision,handoff=handoff,transport_start_ns=start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('suite-dir','case-file','output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    case = json.loads(args.case_file.read_text())
    suite = json.loads((args.suite_dir/'suite.json').read_text())
    scene = Path(case['scene'])
    folder = Path(case['inspection_dir'])
    require(all(digest(p)==sha for p,sha in case['inputs'].items()),'Station inputs changed')
    model = WristModel(case['weights'])
    expected_reset = reset_reference(scene)
    joints = inspection_targets(suite,scene,'late')
    mc, limits = moving_config(), config()
    configure(mc)
    # Obtain the controller and evaluator mappings independently from station configuration.
    out = args.output_dir.resolve()
    out.mkdir()
    rclpy.init()
    executor = IntegratedExecutor(mc['callback_budget_s'])
    control = Inspector(folder,dict(scene_paths={'produce':str(scene)}),mc,joints)
    control.model = model
    control.c['samples_per_pose'] = 1
    executor.add_node(control)
    executor.inspector = control
    evaluator_node=Node('m4d_evaluator',parameter_overrides=[Parameter('use_sim_time',value=True)],
        cli_args=['--ros-args','-r','/sorting/targets:=/sorting/m4c/targets',
                  '-r','/sorting/perception/filter_status:=/sorting/m4c/filter_status'])
    evaluator=IntegratedEvaluator(evaluator_node,executor)
    configure_produce(evaluator.s)
    executor.add_node(evaluator_node)
    executor.startup_clock_pending=control.startup_clock_pending
    executor.diagnostic_context=control.timing_context
    gc_window=FullCollectionWindow()
    controller=node=None
    detached=False
    history=[]
    transport=[]
    started=time.monotonic()
    begin_sim=None
    report=dict(checkpoint='ROS-produce',fixture='scanned_produce',status='FAIL',acceptance_passed=False,
                model_sha256=model.sha,scene_sha256=digest(scene),camera_only=True,
                physical_grasp='NOT_RUN',placement_status='NOT_RUN',final_reset_status='NOT_RUN',
                final_hold_status='NOT_RUN')
    try:
        control.startup();begin_sim=control.now()
        node=Node('m4d_sort_controller',parameter_overrides=[Parameter('use_sim_time',value=True)],
            cli_args=['--ros-args','-r','/sorting/targets:=/sorting/m4c/targets'])
        controller=ProduceController(node,executor,control,None,mc,control.filter_config,limits,
            started+limits['maximum_episode_wall_s'],None)
        configure_produce(controller.s)
        mc.update(class_ids=controller.s['class_ids'],bins=controller.s['class_to_bin'])
        controller.configure_interception('recovery')
        executor.add_node(node);executor.physical=controller
        controller.until(lambda:controller.epoch is not None and controller.belief is not None and len(controller.q)>=9
            and controller.owner.get('owner')=='HOLD' and controller.scene.get('valid')
            and controller.buffer.can_transform('world','panda_hand',rclpy.time.Time()),5.)
        control.until(lambda:bool(evaluator.contact),timeout=5.)
        evaluator.plan['initial_state']=deepcopy(evaluator.contact)
        report['runtime_configuration']=runtime_configuration(evaluator)
        report['planning_configuration']=planning_configuration(evaluator)
        control.until(lambda: graph_ready(evaluator_node, control.get_name(), node.get_name()),
                      timeout=5., sim_timeout=5.)
        report['inspection_isolation']=evaluator.isolation(control.get_name())
        report['pickup_isolation']=evaluator.isolation(node.get_name())
        require(control.running_scene_path == str(scene) and controller.model_sha == model.sha,
                'Launched scene or classifier differs from the batch manifest')
        require(evaluator.contact['bin_names']==['bin_a','bin_b','bin_c']
                and evaluator.contact['bins_present']==[1,1,1], 'Missing three-bin monitor')
        controller.wrist.calibrate()
        report['stationary_wrist_calibration'] = dict(tare_world_z_N=controller.wrist.tare)
        gc_window.begin()
        inspection = inspect(control, out, limits)
        report['inspection'] = inspection
        report['wrist_checks']=evaluator.wrist_checks(inspection['samples']) if inspection['samples'] else []
        decision=inspection['decision']
        require(control.timing.failure is None,'Camera timing failed before execution')
        require(control.owner.get('owner')=='HOLD' and not control.owner.get('busy')
                and not control.refinement_active and control.active_goal is None,'Inspection command source remains active')
        if decision['action']=='PICK_READY':
            report.update(action='PICK_PLACE',policy_path='direct')
            handoff=time.monotonic();control.handed_off=True;control.tracking_active=False;control.operation=None
            executor.startup_clock_pending=None
            controller.enable_pickup(control.route_lease,controller.wrist.tare)
            require(time.monotonic()-handoff<limits['maximum_handoff_wall_s'],'Handoff exceeded its bound')
            controller.current_route();controller.pending=SimpleNamespace(episode_id=controller.epoch.episode_id,
                track_id=controller.lease.route['track_id'],trial_id=case['index'])
            physical=out/'physical';physical.mkdir();controller.run_pending(physical)
            report['controller']=controller.result
            require(controller.result.get('status')=='PASS',controller.result.get('error','Physical controller failed'))
            evaluator.until(lambda:evaluator.control_result is not None and not evaluator.control_state.get('active'),5.)
            report['physical']=evaluator.verify_sort(controller.result,case['expected_class'])
            events=controller.result['events']
            report['continuous_transport']=evaluator.transport_checks(inspection['transport_start_ns'],
                next(e['time_ns'] for e in events if e['phase']=='hold'),mc['belt_speed_m_s'],
                next(e['time_ns'] for e in events if e['phase']=='close'))
            require(control.pickup_timing is not None and control.pickup_timing.report()['status']=='PASS','Wrist timing failed')
            if mc['belt_speed_m_s']<0:
                report['inbound'] = verify_inbound(evaluator.transport, inspection['transport_start_ns'],
                    next(e['time_ns'] for e in events if e['phase']=='close'))
            report.update(physical_grasp='PASS',placement_status='PASS')
        else:
            require(decision['action']=='PASS','Unknown policy action')
            report.update(action='PASS',policy_path='direct')
            control.publish_decision(decision)
            target=control.target();runout=pass_runout_s(target,mc)
            report['pass_runout']=dict(duration_sim_s=runout,start_camera_target=target,
                timing_scope='Camera timing remains strict until the final PASS decision')
            control.tracking_active=False;control.capture_monitoring=False;control.operation=None
            # Inspection has finished. Runout has its own simulation and wall deadlines.
            control.policy_started = None
            executor.startup_clock_pending = None
            pass_begin = control.now()
            stats = deepcopy(control.owner['stats'])
            initial_z = evaluator.plan['initial_state']['tray_xyz'][2]
            def exited():
                require(time.monotonic()-started<limits['maximum_episode_wall_s'],'PASS wall bound exceeded')
                require(control.owner.get('owner')=='HOLD' and not control.owner.get('busy'),'PASS lost exclusive HOLD')
                require(not control.refinement_active and control.active_goal is None,'PASS issued an arm goal')
                require(all(control.q.get(n,0)>.039 for n in ('panda_finger_joint1','panda_finger_joint2')),'PASS closed fingers')
                return control.now()-pass_begin>=round(runout*1e9)
            control.until(exited,timeout=max(.01,limits['maximum_episode_wall_s']-(time.monotonic()-started)),sim_timeout=runout+2.)
            cutoff=control.now()
            control.until(lambda:round(evaluator.contact['sim_time']*1e9)>=cutoff
                and evaluator.transport and round(evaluator.transport[-1]['sim_time']*1e9)>=cutoff,timeout=2.)
            control.stop()
            report['pass_physical']=verify_pass(evaluator.history,evaluator.transport,start_ns=inspection['transport_start_ns'],
                decision_ns=pass_begin,end_ns=cutoff,initial_z=initial_z,exit_x=mc['exit_x_m'],speed=mc['belt_speed_m_s'],
                before_stats=stats,after_stats=control.owner['stats'])
        report['selected_view'] = 'assess'
        require(control.timing.report()['status']=='PASS','Overhead timing did not pass')
        history=deepcopy(evaluator.history);transport=deepcopy(evaluator.transport)
        control.capture_monitoring=False;control.tracking_active=False;control.belt_speed=0.;control.stop()
        controller.input_enabled=False;controller.belt_speed=0.;controller.send_belt()
        executor.remove_node(control);executor.remove_node(node);executor.inspector=None;executor.physical=None;detached=True
        evaluator.reset_manager.expected = expected_reset
        report['reset'] = evaluator.reset_episode()
        require(evaluator.owner.get('owner') == 'HOLD' and not evaluator.owner.get('busy')
                and evaluator.owner['stats']['overlap_violations'] == 0, 'Final exclusive HOLD failed')
        require(report['placement_status']=='PASS','Abstention, no verified placement')
        report.update(status='PASS',acceptance_passed=True,final_reset_status='PASS',final_hold_status='PASS')
    except (Exception,KeyboardInterrupt) as error:
        report['error']=str(error) or 'Interrupted'
        if controller is not None:
            controller.input_enabled=False;controller.cleanup=True;controller.target_required=False;controller.belt_speed=0.;controller.send_belt()
        try:control.stop()
        except Exception as stop_error:report['stop_error']=str(stop_error)
        report['failure_handling']=evaluator.stop_after_failure()
    finally:
        control.capture_monitoring=False;control.belt_speed=0.
        if controller is not None:controller.input_enabled=False;controller.belt_speed=0.;controller.send_belt()
        try:report['image_evidence']=control.flush_capture_images()
        except Exception as error:
            report.update(status='FAIL', acceptance_passed=False)
            report.setdefault('error', str(error))
            report['image_evidence'] = dict(status='FAIL', error=str(error))
        gc_window.restore('episode_finished')
        report.update(final_owner=evaluator.owner.get('owner'),overlap_violations=evaluator.owner.get('stats',{}).get('overlap_violations'),
            elapsed_wall_s=time.monotonic()-started,elapsed_sim_s=(evaluator.now_ns()-begin_sim)/1e9 if begin_sim else None,
            timing=control.timing.report() if control.timing else None,wrist_timing=wrist_timing_report(control))
        write_json(out/'summary.json',report);write_json(out/'inspection-events.json',control.events)
        write_json(out/'physical-trace.json',history or evaluator.history);write_json(out/'transport.json',transport or evaluator.transport)
        if not detached:
            executor.remove_node(control)
            if node is not None:executor.remove_node(node)
        if node is not None:node.destroy_node()
        executor.remove_node(evaluator_node);control.destroy_node();evaluator_node.destroy_node();executor.shutdown();rclpy.try_shutdown()
    print(json.dumps({k:report.get(k) for k in ('status','fixture','action','policy_path','physical_grasp','placement_status','final_reset_status','final_hold_status','error')},indent=2))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
