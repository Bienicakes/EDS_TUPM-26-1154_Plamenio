from flask_wtf import FlaskForm
from flask_wtf.file import FileField, FileAllowed
from wtforms import StringField, PasswordField, SelectField, SubmitField
from wtforms.validators import DataRequired, Email, Length, EqualTo


class RegistrationForm(FlaskForm):
    display_name = StringField(
        "Full Name",
        validators=[DataRequired(), Length(min=2, max=100)]
    )
    email = StringField(
        "Email",
        validators=[DataRequired(), Email(), Length(max=120)]
    )
    password = PasswordField(
        "Password",
        validators=[DataRequired(), Length(min=6, max=64)]
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[DataRequired(), EqualTo("password", message="Passwords must match.")]
    )
    role = SelectField(
        "Access Role",
        choices=[("researcher", "Researcher"), ("evaluator", "Evaluator")],
        default="researcher"
    )
    submit = SubmitField("Create Account")


class LoginForm(FlaskForm):
    email = StringField("Email", validators=[DataRequired(), Email(), Length(max=120)])
    password = PasswordField("Password", validators=[DataRequired()])
    submit = SubmitField("Sign In")


class ProfileForm(FlaskForm):
    display_name = StringField("Display Name", validators=[DataRequired(), Length(max=100)])
    avatar = FileField(
        "Profile Picture (.jpg, .jpeg, .png)",
        validators=[FileAllowed(["jpg", "jpeg", "png"], "Images only (.jpg, .jpeg, .png)!")]
    )
    submit = SubmitField("Update Profile")