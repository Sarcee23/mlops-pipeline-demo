import unittest

from rbac import ROLE_PERMISSIONS, Role, can


class RbacTests(unittest.TestCase):
    def test_three_roles_are_configured(self) -> None:
        self.assertEqual(
            set(ROLE_PERMISSIONS),
            {Role.DATA_ENGINEER, Role.DATA_ANALYST, Role.ML_ENGINEER},
        )

    def test_engineer_can_upload_and_access_all_layers(self) -> None:
        self.assertTrue(can(Role.DATA_ENGINEER, "upload", "all"))
        self.assertTrue(can(Role.DATA_ENGINEER, "read", "bronze"))
        self.assertTrue(can(Role.DATA_ENGINEER, "read", "silver"))
        self.assertTrue(can(Role.DATA_ENGINEER, "read", "gold"))

    def test_analyst_is_limited_to_silver_and_gold(self) -> None:
        self.assertFalse(can(Role.DATA_ANALYST, "upload", "all"))
        self.assertFalse(can(Role.DATA_ANALYST, "read", "bronze"))
        self.assertTrue(can(Role.DATA_ANALYST, "read", "silver"))
        self.assertTrue(can(Role.DATA_ANALYST, "read", "gold"))

    def test_ml_engineer_is_limited_to_gold(self) -> None:
        self.assertFalse(can(Role.ML_ENGINEER, "upload", "all"))
        self.assertFalse(can(Role.ML_ENGINEER, "read", "bronze"))
        self.assertFalse(can(Role.ML_ENGINEER, "read", "silver"))
        self.assertTrue(can(Role.ML_ENGINEER, "read", "gold"))


if __name__ == "__main__":
    unittest.main()
