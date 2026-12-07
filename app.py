import json
import os
import uuid
from flask import Flask, render_template, redirect, url_for, flash, send_from_directory, abort
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename

from models import db, User
from forms import RegistrationForm, LoginForm, ProfileForm
from analysis.pipeline import run_ren04_pipeline  # verify exact function name in analysis/pipeline.py

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RESULTS_JSON = os.path.join(BASE_DIR, "outputs", "tables", "ren04_results.json")
STATIC_CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "static")
CLEANED_DATA_DIR = os.path.join(BASE_DIR, "data")


def _load_results():
    if not os.path.exists(RESULTS_JSON):
        return None
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "tupm-26-1154-bien-plamenio-secret-key")
    os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "instance", "app.db")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "static", "uploads")
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    db.init_app(app)

    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.login_message_category = "error"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    with app.app_context():
        db.create_all()

    @app.route("/")
    def home():
        return render_template("home.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        form = RegistrationForm()
        if form.validate_on_submit():
            existing = User.query.filter_by(email=form.email.data.strip()).first()
            if existing:
                flash("Email already registered.", "error")
                return redirect(url_for("register"))
            user = User(
                email=form.email.data.strip(),
                role=form.role.data,
                display_name=form.email.data.split("@")[0].title(),
            )
            user.set_password(form.password.data)
            db.session.add(user)
            db.session.commit()
            flash("Account created successfully! Please log in.", "success")
            return redirect(url_for("login"))
        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        form = LoginForm()
        if form.validate_on_submit():
            user = User.query.filter_by(email=form.email.data.strip()).first()
            if user and user.check_password(form.password.data):
                login_user(user)
                flash(f"Welcome back, {user.display_name or user.email}!", "success")
                return redirect(url_for("dashboard"))
            flash("Invalid email or password.", "error")
        return render_template("login.html", form=form)

    @app.route("/logout")
    @login_required
    def logout():
        logout_user()
        flash("You have been logged out.", "success")
        return redirect(url_for("home"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        results = _load_results()
        return render_template("dashboard.html", results=results)

    @app.route("/run-analysis", methods=["POST"])
    @login_required
    def run_analysis():
        try:
            run_ren04_pipeline()
            flash("REN-04 SCADA pipeline completed and outputs updated.", "success")
        except Exception as exc:
            flash(f"Pipeline execution failed: {exc}", "error")
        return redirect(url_for("dashboard"))

    @app.route("/outputs/<kind>/<path:filename>")
    @login_required
    def serve_output(kind, filename):
        safe_name = secure_filename(filename)
        if not safe_name or safe_name != filename:
            abort(404)
        if kind == "charts":
            directory = STATIC_CHARTS_DIR
        elif kind == "data":
            directory = CLEANED_DATA_DIR
        else:
            abort(404)
        full_path = os.path.join(directory, safe_name)
        if not os.path.isfile(full_path):
            abort(404)
        return send_from_directory(directory, safe_name, as_attachment=(kind == "data"))

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        form = ProfileForm(obj=current_user)
        if form.validate_on_submit():
            current_user.display_name = form.display_name.data.strip()
            if form.avatar.data:
                raw_name = secure_filename(form.avatar.data.filename)
                if raw_name:
                    unique_name = f"{uuid.uuid4().hex[:8]}_{raw_name}"
                    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
                    form.avatar.data.save(save_path)
                    current_user.image_filename = unique_name
            db.session.commit()
            flash("Profile updated successfully!", "success")
            return redirect(url_for("profile"))
        return render_template("profile.html", form=form)

    @app.errorhandler(404)
    def page_not_found(e):
        return render_template("404.html"), 404

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)