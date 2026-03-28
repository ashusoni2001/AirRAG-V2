"""Tests for auth models and permission logic."""

import pytest

from airrag.auth.models import DocumentPermission, Role, User
from airrag.auth.permissions import can_delete_document, can_download, can_manage_users, can_upload


@pytest.fixture
def admin():
    return User(user_id="admin1", role=Role.ADMIN, is_active=True)


@pytest.fixture
def employee():
    return User(user_id="emp1", role=Role.EMPLOYEE, is_active=True)


@pytest.fixture
def inactive_admin():
    return User(user_id="admin2", role=Role.ADMIN, is_active=False)


class TestCanDownload:
    def test_admin_can_always_download(self, admin):
        assert can_download(admin, has_doc_permission=False) is True

    def test_employee_with_permission(self, employee):
        assert can_download(employee, has_doc_permission=True) is True

    def test_employee_without_permission(self, employee):
        assert can_download(employee, has_doc_permission=False) is False

    def test_none_user(self):
        assert can_download(None, has_doc_permission=True) is False

    def test_inactive_admin_denied(self, inactive_admin):
        assert can_download(inactive_admin, has_doc_permission=False) is False

    def test_inactive_employee_denied(self):
        user = User(user_id="x", role=Role.EMPLOYEE, is_active=False)
        assert can_download(user, has_doc_permission=True) is False


class TestCanUpload:
    def test_admin_can_upload(self, admin):
        assert can_upload(admin) is True

    def test_employee_cannot_upload(self, employee):
        assert can_upload(employee) is False

    def test_none_user(self):
        assert can_upload(None) is False

    def test_inactive_admin(self, inactive_admin):
        assert can_upload(inactive_admin) is False


class TestCanDeleteDocument:
    def test_admin_can_delete(self, admin):
        assert can_delete_document(admin) is True

    def test_employee_cannot_delete(self, employee):
        assert can_delete_document(employee) is False


class TestCanManageUsers:
    def test_admin_can_manage(self, admin):
        assert can_manage_users(admin) is True

    def test_employee_cannot_manage(self, employee):
        assert can_manage_users(employee) is False


class TestRoleEnum:
    def test_role_values(self):
        assert Role.ADMIN.value == "admin"
        assert Role.EMPLOYEE.value == "employee"

    def test_role_from_string(self):
        assert Role("admin") == Role.ADMIN
        assert Role("employee") == Role.EMPLOYEE

    def test_role_invalid(self):
        with pytest.raises(ValueError):
            Role("superadmin")


class TestUserModel:
    def test_default_user(self):
        user = User(user_id="test")
        assert user.role == Role.EMPLOYEE
        assert user.is_active is True
        assert user.display_name == ""
        assert user.channel == ""

    def test_user_with_channel(self):
        user = User(
            user_id="wa_123", role=Role.EMPLOYEE,
            channel="whatsapp", channel_user_id="919876543210",
        )
        assert user.channel == "whatsapp"
        assert user.channel_user_id == "919876543210"
