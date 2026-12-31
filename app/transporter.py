from decimal import Decimal
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for

from .services.shipment_service import (
    ALLOWED_MILESTONE_EVENTS,
    get_transporter_assignment,
    list_transporter_assignments,
    respond_to_assignment,
    update_segment_milestone,
)
from .services.wallet_service import get_or_create_wallet, list_wallet_transactions
from .utils.decorators import web_login_required

transporter_bp = Blueprint("transporter", __name__, url_prefix="/transporter")


@transporter_bp.route("/dashboard")
@web_login_required("transporter")
def dashboard():
    uid = session["user_id"]
    assignments = list_transporter_assignments(uid)
    pending_count = sum(1 for a in assignments if a.assignment_status == "PENDING")
    accepted_count = sum(
        1 for a in assignments if a.assignment_status == "ACCEPTED" and a.route_segment.status != "COMPLETED"
    )
    completed_count = sum(
        1 for a in assignments if a.assignment_status == "ACCEPTED" and a.route_segment.status == "COMPLETED"
    )
    wallet = get_or_create_wallet(uid)
    wallet_txns = list_wallet_transactions(uid, limit=20)
    total_earnings = sum(
        (Decimal(t.amount) for t in wallet_txns if t.txn_type == "SEGMENT_PAYOUT"),
        Decimal("0.00"),
    )
    return render_template(
        "transporter/dashboard.html",
        assignments=assignments,
        pending_count=pending_count,
        accepted_count=accepted_count,
        completed_count=completed_count,
        wallet=wallet,
        wallet_txns=wallet_txns,
        total_earnings=total_earnings,
    )


@transporter_bp.route("/assignments/<int:aid>")
@web_login_required("transporter")
def assignment_detail(aid):
    try:
        assignment = get_transporter_assignment(aid, session["user_id"])
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    return render_template(
        "transporter/assignment_detail.html",
        assignment=assignment,
        segment=assignment.route_segment,
        shipment=assignment.route_segment.shipment,
        allowed_milestones=ALLOWED_MILESTONE_EVENTS,
    )


@transporter_bp.route("/assignments/<int:aid>/respond", methods=["POST"])
@web_login_required("transporter")
def respond_assignment(aid):
    decision = request.form.get("decision", "")
    reason = request.form.get("reason", "")
    try:
        assignment = respond_to_assignment(
            assignment_id=aid,
            transporter_id=session["user_id"],
            decision=decision,
            reason=reason,
            registry=getattr(current_app, "shipment_chain", None),
        )
        flash(f"Assignment marked as {assignment.assignment_status}.", "success")
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "danger")
    return redirect(url_for("transporter.assignment_detail", aid=aid))


@transporter_bp.route("/segments/<int:seg_id>/event", methods=["POST"])
@web_login_required("transporter")
def segment_event(seg_id):
    event_type = request.form.get("event_type", "")
    description = request.form.get("description", "")
    aid = request.form.get("assignment_id", type=int)
    try:
        ev = update_segment_milestone(
            segment_id=seg_id,
            transporter_id=session["user_id"],
            event_type=event_type,
            description=description,
            registry=getattr(current_app, "shipment_chain", None),
        )
        flash(f"Milestone '{ev.event_type}' recorded.", "success")
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "danger")

    if aid:
        return redirect(url_for("transporter.assignment_detail", aid=aid))
    return redirect(url_for("transporter.dashboard"))
