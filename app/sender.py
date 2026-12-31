from collections import Counter

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for

from .models import Hub, Shipment, User
from .services.shipment_service import (
    assign_transporter_to_segment,
    create_sender_shipment,
    get_sender_shipment,
)
from .services.wallet_service import (
    configure_shipment_payments,
    fund_transport_escrow,
    get_or_create_shipment_escrow,
    get_or_create_wallet,
    list_wallet_transactions,
)
from .utils.decorators import web_login_required

sender_bp = Blueprint("sender", __name__, url_prefix="/sender")


@sender_bp.route("/dashboard")
@web_login_required("sender")
def dashboard():
    uid = session["user_id"]
    shipments = Shipment.query.filter_by(sender_id=uid).order_by(Shipment.created_at.desc()).all()
    status_counts = dict(Counter(s.status for s in shipments))
    wallet = get_or_create_wallet(uid)
    wallet_txns = list_wallet_transactions(uid, limit=15)
    return render_template(
        "sender/dashboard.html",
        shipments=shipments,
        total_shipments=len(shipments),
        status_counts=status_counts,
        wallet=wallet,
        wallet_txns=wallet_txns,
    )


@sender_bp.route("/shipments/new", methods=["GET", "POST"])
@web_login_required("sender")
def create_shipment():
    receivers = User.query.filter_by(role="receiver", is_active=True).order_by(User.username.asc()).all()
    hubs = Hub.query.order_by(Hub.hub_name.asc()).all()

    if request.method == "POST":
        receiver_id = request.form.get("receiver_id", type=int)
        source = request.form.get("source", "")
        destination = request.form.get("destination", "")

        names = request.form.getlist("product_name[]")
        qtys = request.form.getlist("quantity[]")
        vals = request.form.getlist("declared_value[]")
        items = [
            {"product_name": n, "quantity": q, "declared_value": v}
            for n, q, v in zip(names, qtys, vals)
        ]

        src_hubs = request.form.getlist("source_hub_id[]")
        dst_hubs = request.form.getlist("destination_hub_id[]")
        segments = [
            {"source_hub_id": s, "destination_hub_id": d}
            for s, d in zip(src_hubs, dst_hubs)
        ]

        try:
            ship = create_sender_shipment(
                sender_id=session["user_id"],
                receiver_id=receiver_id,
                source=source,
                destination=destination,
                items=items,
                segments=segments,
                registry=getattr(current_app, "shipment_chain", None),
            )
            flash(f"Shipment {ship.tracking_number} created.", "success")
            return redirect(url_for("sender.shipment_detail", sid=ship.id))
        except ValueError as exc:
            flash(str(exc), "danger")

    return render_template("sender/shipment_new.html", receivers=receivers, hubs=hubs)


@sender_bp.route("/shipments/<int:sid>")
@web_login_required("sender")
def shipment_detail(sid):
    try:
        ship = get_sender_shipment(sid, session["user_id"])
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    transporters = User.query.filter_by(role="transporter", is_active=True).order_by(User.username.asc()).all()
    wallet = get_or_create_wallet(session["user_id"])
    escrow = ship.escrow
    return render_template("sender/shipment_detail.html", shipment=ship, transporters=transporters, wallet=wallet, escrow=escrow)


@sender_bp.route("/shipments/<int:sid>/configure-payment", methods=["POST"])
@web_login_required("sender")
def configure_payment(sid):
    try:
        ship = get_sender_shipment(sid, session["user_id"])
        invoice_amount = request.form.get("invoice_amount", "")
        segment_fees = {
            seg.id: request.form.get(f"segment_fee_{seg.id}", "0.00")
            for seg in ship.segments
        }
        configure_shipment_payments(sid, session["user_id"], invoice_amount, segment_fees)
        flash("Shipment invoice and transport fees configured.", "success")
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "danger")
    return redirect(url_for("sender.shipment_detail", sid=sid))


@sender_bp.route("/shipments/<int:sid>/fund-transport", methods=["POST"])
@web_login_required("sender")
def fund_transport(sid):
    idem_key = request.form.get("idempotency_key")
    try:
        fund_transport_escrow(sid, session["user_id"], idempotency_key=idem_key)
        flash("Transportation escrow funded and locked.", "success")
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "danger")
    return redirect(url_for("sender.shipment_detail", sid=sid))


@sender_bp.route("/shipments/<int:sid>/assign", methods=["POST"])
@web_login_required("sender")
def assign_segment(sid):
    seg_id = request.form.get("segment_id", type=int)
    transporter_id = request.form.get("transporter_id", type=int)
    try:
        assign_transporter_to_segment(
            shipment_id=sid,
            sender_id=session["user_id"],
            segment_id=seg_id,
            transporter_id=transporter_id,
            registry=getattr(current_app, "shipment_chain", None),
        )
        flash("Transporter assigned to segment.", "success")
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "danger")
    return redirect(url_for("sender.shipment_detail", sid=sid))
