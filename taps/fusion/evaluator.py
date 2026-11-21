"""Cross-camera ADAS threat fusion evaluator."""

from __future__ import annotations

from taps.models.telemetry import (
    DriverTelemetry,
    RoadTelemetry,
    ThreatAssessment,
    ThreatLevel,
)


class ThreatFusionEvaluator:
    """
    Combines in-cabin driver telemetry with forward road perception
    telemetry into a 4-tier safety assessment.
    """

    @staticmethod
    def evaluate(
        driver_tel: DriverTelemetry,
        road_tel: RoadTelemetry,
    ) -> ThreatAssessment:
        driver_inattentive = driver_tel.is_inattentive
        closest_dist = road_tel.closest_distance

        if not road_tel.ego_is_moving:
            if not driver_tel.calibrated:
                return ThreatAssessment(
                    level=ThreatLevel.CAUTION,
                    badge_text="SYSTEM INITIALIZING: CALIBRATING DRIVER BASELINE",
                    badge_color=(0, 215, 255),
                    banner_text=None,
                    requires_audio=False,
                )
            lead_str = (
                f" (LEAD AT {closest_dist:.1f}m)"
                if (closest_dist is not None and closest_dist < 25.0)
                else ""
            )
            return ThreatAssessment(
                level=ThreatLevel.NORMAL,
                badge_text=f"VEHICLE STOPPED{lead_str} - SAFE STANDBY",
                badge_color=(40, 175, 40),
                banner_text=None,
                requires_audio=False,
            )

        if (road_tel.collision_warning or road_tel.cut_in_warning) and driver_inattentive:
            cause = (
                "SLEEPING"
                if driver_tel.is_drowsy
                else ("MISSING" if driver_tel.face_missing else "DISTRACTED")
            )
            hazard_desc = (
                "COLLISION IMMINENT"
                if road_tel.collision_warning
                else "CUT-IN / PEDESTRIAN RISK"
            )
            return ThreatAssessment(
                level=ThreatLevel.CRITICAL,
                badge_text=f"CRITICAL: {hazard_desc} & DRIVER {cause}!",
                badge_color=(0, 0, 240),
                banner_text=f"EMERGENCY: {hazard_desc} AHEAD WHILE DRIVER IS {cause}! BRAKE NOW!",
                requires_audio=True,
            )

        if road_tel.collision_warning:
            dist_str = f" ({closest_dist:.1f}m)" if closest_dist else ""
            return ThreatAssessment(
                level=ThreatLevel.WARNING,
                badge_text=f"WARNING: COLLISION HAZARD{dist_str}",
                badge_color=(0, 69, 255),
                banner_text=f"COLLISION WARNING: VEHICLE IN PATH{dist_str} - BRAKE IMMEDIATELY",
                requires_audio=False,
            )

        if road_tel.cut_in_warning:
            return ThreatAssessment(
                level=ThreatLevel.WARNING,
                badge_text=f"WARNING: {road_tel.cut_in_warning}",
                badge_color=(0, 100, 255),
                banner_text="CAUTION: LATERAL VEHICLE CUT-IN / CROSSING IN EGO PATH",
                requires_audio=False,
            )

        if road_tel.stop_infra_warning and driver_inattentive:
            return ThreatAssessment(
                level=ThreatLevel.WARNING,
                badge_text=f"WARNING: {road_tel.stop_infra_warning} & DRIVER DISTRACTED",
                badge_color=(0, 80, 255),
                banner_text=f"INFRASTRUCTURE HAZARD: {road_tel.stop_infra_warning} - DRIVER LOOK STRAIGHT!",
                requires_audio=False,
            )

        if driver_tel.is_drowsy:
            return ThreatAssessment(
                level=ThreatLevel.WARNING,
                badge_text=f"FATIGUE WARNING: EYES CLOSED ({driver_tel.closed_duration:.1f}s)",
                badge_color=(0, 120, 255),
                banner_text="FATIGUE ALERT: PROLONGED EYE CLOSURE DETECTED - WAKE UP!",
                requires_audio=False,
            )

        if driver_tel.is_distracted:
            return ThreatAssessment(
                level=ThreatLevel.WARNING,
                badge_text=f"DISTRACTION WARNING: EYES OFF ROAD ({driver_tel.distracted_duration:.1f}s)",
                badge_color=(0, 140, 255),
                banner_text="DISTRACTION ALERT: LOOK FORWARD AT THE ROAD!",
                requires_audio=False,
            )

        if driver_tel.face_missing:
            return ThreatAssessment(
                level=ThreatLevel.WARNING,
                badge_text=f"SAFETY ALERT: DRIVER NOT DETECTED ({driver_tel.missing_duration:.1f}s)",
                badge_color=(0, 120, 255),
                banner_text="MONITOR ALERT: DRIVER FACE OCCLUDED OR OUT OF VIEW",
                requires_audio=False,
            )

        if road_tel.stop_infra_warning:
            return ThreatAssessment(
                level=ThreatLevel.CAUTION,
                badge_text=f"CAUTION: {road_tel.stop_infra_warning}",
                badge_color=(0, 215, 255),
                banner_text=None,
                requires_audio=False,
            )

        if driver_tel.is_yawning:
            return ThreatAssessment(
                level=ThreatLevel.CAUTION,
                badge_text="CAUTION: DRIVER YAWNING (FATIGUE SIGNS)",
                badge_color=(0, 215, 255),
                banner_text=None,
                requires_audio=False,
            )

        if not driver_tel.calibrated:
            return ThreatAssessment(
                level=ThreatLevel.CAUTION,
                badge_text="SYSTEM INITIALIZING: CALIBRATING DRIVER BASELINE",
                badge_color=(0, 215, 255),
                banner_text=None,
                requires_audio=False,
            )

        if closest_dist is not None and closest_dist < 15.0:
            return ThreatAssessment(
                level=ThreatLevel.CAUTION,
                badge_text=f"FOLLOWING TRAFFIC ({closest_dist:.1f}m)",
                badge_color=(0, 220, 240),
                banner_text=None,
                requires_audio=False,
            )

        return ThreatAssessment(
            level=ThreatLevel.NORMAL,
            badge_text="ALL SYSTEMS NORMAL - DRIVER ATTENTIVE | ROAD CLEAR",
            badge_color=(40, 175, 40),
            banner_text=None,
            requires_audio=False,
        )
