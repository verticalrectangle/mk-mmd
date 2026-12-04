"""The suite builds as the library's defaults say, whatever the user's config says: in Blender unless a test names
another backend, native stamps off unless a test makes them."""
import os

os.environ["MK_BUILD"] = "blender"
os.environ["MK_NATIVE_STAMPS"] = "0"
