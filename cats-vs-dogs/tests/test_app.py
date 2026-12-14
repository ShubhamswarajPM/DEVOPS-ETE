import io
import unittest

import app


class CatsVsDogsRouteTests(unittest.TestCase):
    def setUp(self):
        app.app.config["TESTING"] = True
        self.client = app.app.test_client()

    def test_health_endpoint_returns_ok_and_version(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"status": "ok", "version": app.APP_VERSION},
        )

    def test_homepage_displays_upload_form_and_version(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'name="image"', response.data)
        self.assertIn(f"v{app.APP_VERSION}".encode(), response.data)

    def test_invalid_image_content_is_rejected(self):
        response = self.client.post(
            "/",
            data={"image": (io.BytesIO(b"not an image"), "invalid.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"image could not be read", response.data)

    def test_unsupported_image_extension_is_rejected(self):
        response = self.client.post(
            "/",
            data={"image": (io.BytesIO(b"not an image"), "invalid.gif")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose a JPG, PNG, or WebP image", response.data)


if __name__ == "__main__":
    unittest.main()
