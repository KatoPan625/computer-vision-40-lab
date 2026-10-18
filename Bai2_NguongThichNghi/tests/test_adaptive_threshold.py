import numpy as np
import pytest
from src.adaptive_threshold import adaptive_threshold
from src.integral_image import local_mean_std


@pytest.mark.parametrize('radius',[0,1,5])
@pytest.mark.parametrize('method',['bradley','sauvola'])
@pytest.mark.parametrize('t,k',[(.05,.15),(.15,.34),(.25,.5)])
def test_matches_independent_window_reference(radius,method,t,k):
    img=np.array([[0,255,30],[200,100,15],[40,80,250]],dtype=np.uint8)
    before=img.copy(); expected=np.empty_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            patch=img[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1].astype(float)
            m,s=patch.mean(),patch.std()
            threshold=m*(1-t) if method=='bradley' else m*(1+k*(s/128-1))
            expected[y,x]=0 if img[y,x]<threshold else 255
    actual=adaptive_threshold(img,radius,method,t,k)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(img,before)
    assert actual.dtype==np.uint8 and actual.shape==img.shape
    assert set(np.unique(actual))<={0,255}


@pytest.mark.parametrize('method',['bradley','sauvola'])
def test_equal_threshold_is_background(method):
    np.testing.assert_array_equal(adaptive_threshold(np.zeros((2,3),dtype=np.uint8),1,method),255)


def test_squared_sum_exceeds_int32():
    img=np.full((320,320),255,dtype=np.uint8)
    assert 255**2*img.size>np.iinfo(np.int32).max
    mean,std=local_mean_std(img,320)
    np.testing.assert_allclose(mean,255);np.testing.assert_allclose(std,0)
    assert np.isfinite(std).all()


@pytest.mark.parametrize('kwargs',[
    {'radius':-1},{'radius':1.5},{'radius':True},{'method':'invalid'},
    {'t':-0.1},{'t':1},{'k':1.1},{'t':np.nan},{'k':np.inf},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):adaptive_threshold(np.zeros((2,2),dtype=np.uint8),**kwargs)


@pytest.mark.parametrize('img',[np.zeros((0,2),dtype=np.uint8),np.zeros((2,2,3),dtype=np.uint8),np.zeros((2,2),dtype=float)])
def test_invalid_image(img):
    with pytest.raises(ValueError):adaptive_threshold(img)
