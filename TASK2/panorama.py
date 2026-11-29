#####TUWIEN - CV: Task2 - Image Stitching
#####*********+++++++++*******++++INSERT GROUP NO. HERE
from typing import List
from scipy import ndimage
import matplotlib.pyplot as plt
import numpy as np
import cv2


def get_simple(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Stitch the final panorama with the calculated panorama extents
    by transforming every image to the same coordinate system as the center image. Use the dot product
    of the translation matrix 'T' and the homography per image 'H' as transformation matrix.
    HINT: cv2.warpPerspective(..), cv2.addWeighted(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) panorama image ([height x width x 3])
    """
    
    # student_code start
    num_images = len(images)
    result = np.zeros((height, width, 3), dtype=np.float32)

    for i in range(num_images):
        # Combined transformation: translate then warp to reference
        M = T @ H[i]
        warped = cv2.warpPerspective(images[i], M, (width, height))
        # Overlay: where warped image is not black, replace result
        mask = (warped > 0).any(axis=2)
        result[mask] = warped[mask]

    result = np.clip(result, 0, 255).astype(np.uint8)
    return result
    # student_code end
        
    return result


def get_blended(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Use the equation from the assignment description to overlay transformed
    images by blending the overlapping colors with the respective alpha values
    HINT: ndimage.distance_transform_edt(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) blended panorama image ([height x width x 3])
    """
    
    # student_code start

    weighted_cols = np.zeros((height, width, 3), dtype=np.float32)
    alpha_sum = np.zeros((height, width), dtype=np.float32)
    num_images = len(images)

    for i in range(num_images):
        img = images[i]
        hom = H[i]

        img_height, img_width = img.shape[:2]
        alpha = np.ones((img_height, img_width), dtype=np.float32)
        alpha[0, :] = 0
        alpha[-1, :] = 0
        alpha[:, 0] = 0
        alpha[:, -1] = 0

        alpha = ndimage.distance_transform_edt(alpha)
        #print(alpha.max())
        alpha = alpha / alpha.max()

        trans = T @ hom

        warped_img = cv2.warpPerspective(img, trans, (width, height))
        warped_alpha = cv2.warpPerspective(alpha, trans, (width, height))

        stacked_warped_alpha = np.stack((warped_alpha, warped_alpha, warped_alpha), axis=-1)
        weighted_cols += warped_img * stacked_warped_alpha
        alpha_sum += warped_alpha

    result = np.zeros((height, width, 3), dtype=np.float32)
    valid = alpha_sum > 0
    stacked_alpha_sum = np.stack((alpha_sum, alpha_sum, alpha_sum), axis = -1)
    result[valid] = weighted_cols[valid] / stacked_alpha_sum[valid]

    result = np.clip(result, 0, 255).astype(np.uint8)

    # student_code end

    return result
