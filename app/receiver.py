from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for

from .services.shipment_service import (
    confirm_shipment_delivery,
    get_receiver_shipment,
    list_receiver_shipments,
    verify_shipment_history,
)
from .utils.decorators import web_login_required

receiver_bp = Blueprint("receiver", __name__, url_prefix="/receiver")


@receiver_bp.route("/dashboard")
@web_login_required("receiver")
def dashboard():
    uid = session["user_id"]
    shipments = list_receiver_shipments(uid)
    in_transit_count = sum(
        1 for s in shipments if s.status in ("ASSIGNED", "ACCEPTED", "IN_TRANSIT", "AT_HUB")
    )
    delivered_count = sum(1 for s in shipments if s.status == "DELIVERED")
    return render_template(
        "receiver/dashboard.html",
        shipments=shipments,
        total_shipments=len(shipments),
        in_transit_count=in_transit_count,
        delivered_count=delivered_count,
    )


@receiver_bp.route("/shipments/<int:sid>")
@web_login_required("receiver")
def shipment_detail(sid):
    try:
        ship = get_receiver_shipment(sid, session["user_id"])
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)

    registry = getattr(current_app, "shipment_chain", None)
    verifications = verify_shipment_history(ship, registry=registry)
    all_segments_completed = bool(ship.segments) and all(s.status == "COMPLETED" for s in ship.segments)
    return render_template(
        "receiver/shipment_detail.html",
        shipment=ship,
        verifications=verifications,
        all_segments_completed=all_segments_completed,
    )


@receiver_bp.route("/shipments/<int:sid>/confirm", methods=["POST"])
@web_login_required("receiver")
def confirm_delivery(sid):
    comments = request.form.get("comments", "")
    try:
        ship = confirm_shipment_delivery(
            shipment_id=sid,
            receiver_id=session["user_id"],
            comments=comments,
            registry=getattr(current_app, "shipment_chain", None),
        )
        flash(f"Delivery confirmed for shipment {ship.tracking_number}.", "success")
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "danger")
    return redirect(url_for("receiver.shipment_detail", sid=sid))
