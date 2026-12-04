import os

# api.main membaca env ini saat import, jadi harus diisi sebelum test di-load.
os.environ["IMAGE_BASE_URL"] = "http://test/images/"
